//! Authenticated origin pulls: Cloudflare proves, on every connection it makes
//! to the TLS entrance, that it is pulling for one of this estate's zones.
//!
//! The origin lock ([`crate::guard::origin`]) admits a public request only from
//! a Cloudflare edge. But every Cloudflare customer's traffic comes from those
//! same edges, so another account's zone, or a Worker, pointed at this origin's
//! address arrives from a Cloudflare address too — past every setting of this
//! estate's zones, naming any visitor it likes. So each zone presents a client
//! certificate signed by a CA of the estate's own ([`create`]), uploaded to
//! Cloudflare as the zone's origin-pull certificate, and the entrance asks every
//! client for one ([`verifier`]). A connection that presents one the CA signed
//! carries [`OriginPull`] on its requests; the door refuses a Cloudflare edge
//! whose connection did not.
//!
//! The certificate is asked for, not required, at the handshake: a member
//! dialling in, the CA validating a name and a client of the LAN present none
//! and are admitted by the door's own rules. One that presents a certificate
//! the CA did not sign fails its handshake.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use rcgen::{
    BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair,
    KeyUsagePurpose,
};
use rustls::crypto::ring::default_provider;
use rustls::server::danger::ClientCertVerifier;
use rustls::server::{ServerConnection, WebPkiClientVerifier};
use rustls::RootCertStore;
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::CertificateDer;
use time::{Duration, OffsetDateTime};

/// Marks a request whose connection presented the estate's origin-pull
/// certificate: Cloudflare, pulling for one of the estate's zones.
#[derive(Clone, Copy, Debug)]
pub struct OriginPull;

/// The CA's certificate, which the entrance trusts.
pub const CA_FILE: &str = "origin-pull-ca.pem";
/// The CA's key, kept to sign the next client certificate.
pub const CA_KEY_FILE: &str = "origin-pull-ca.key";
/// The client certificate and its key, uploaded to each zone.
pub const CLIENT_FILE: &str = "origin-pull-client.pem";
pub const CLIENT_KEY_FILE: &str = "origin-pull-client.key";

/// How long the CA is good for.
const CA_YEARS: i64 = 20;
/// How long a client certificate is good for.
const CLIENT_YEARS: i64 = 10;

/// The CA and a client certificate it signed, as PEM text.
pub struct Made {
    pub ca: String,
    pub ca_key: String,
    pub client: String,
    pub client_key: String,
}

/// Make a CA and a client certificate it signed, valid from `now`.
pub fn make(now: OffsetDateTime) -> Result<Made> {
    let ca_key = KeyPair::generate().context("generating the CA's key")?;
    let mut ca = CertificateParams::new(Vec::<String>::new())?;
    ca.distinguished_name
        .push(DnType::CommonName, "origin pull CA");
    ca.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
    ca.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    ca.not_before = now - Duration::days(1);
    ca.not_after = now + Duration::days(365 * CA_YEARS);
    let ca_cert = ca.self_signed(&ca_key).context("signing the CA")?;
    let ca_pem = ca_cert.pem();
    let ca_key_pem = ca_key.serialize_pem();
    let issuer = Issuer::new(ca, ca_key);

    let client_key = KeyPair::generate().context("generating the client's key")?;
    let mut client = CertificateParams::new(Vec::<String>::new())?;
    client
        .distinguished_name
        .push(DnType::CommonName, "origin pull");
    client.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    client.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];
    client.not_before = now - Duration::days(1);
    client.not_after = now + Duration::days(365 * CLIENT_YEARS);
    let client_cert = client
        .signed_by(&client_key, &issuer)
        .context("signing the client certificate")?;
    Ok(Made {
        ca: ca_pem,
        ca_key: ca_key_pem,
        client: client_cert.pem(),
        client_key: client_key.serialize_pem(),
    })
}

/// Write a fresh CA and client certificate into `dir` as [`CA_FILE`],
/// [`CA_KEY_FILE`], [`CLIENT_FILE`] and [`CLIENT_KEY_FILE`]; refused when any
/// of them is already there.
pub fn create(dir: &Path) -> Result<()> {
    let names = [CA_FILE, CA_KEY_FILE, CLIENT_FILE, CLIENT_KEY_FILE];
    if let Some(there) = names.iter().map(|n| dir.join(n)).find(|p| p.exists()) {
        bail!("{} already exists", there.display());
    }
    let made = make(OffsetDateTime::now_utc())?;
    fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    for (name, text) in names
        .iter()
        .zip([&made.ca, &made.ca_key, &made.client, &made.client_key])
    {
        let path = dir.join(name);
        fs::write(&path, text).with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}

/// A verifier that asks every client for a certificate, accepts one the CA in
/// `ca_file` signed, refuses any other, and lets a client present none.
pub fn verifier(ca_file: &Path) -> Result<Arc<dyn ClientCertVerifier>> {
    let pem = fs::read(ca_file).with_context(|| format!("reading {}", ca_file.display()))?;
    trusting(&pem).with_context(|| format!("the origin-pull CA in {}", ca_file.display()))
}

/// [`verifier`] over the CA certificates in `pem`.
fn trusting(pem: &[u8]) -> Result<Arc<dyn ClientCertVerifier>> {
    let mut roots = RootCertStore::empty();
    for cert in CertificateDer::pem_slice_iter(pem) {
        roots.add(cert.context("a certificate does not parse")?)?;
    }
    if roots.is_empty() {
        bail!("it holds no certificate");
    }
    Ok(
        WebPkiClientVerifier::builder_with_provider(Arc::new(roots), Arc::new(default_provider()))
            .allow_unauthenticated()
            .build()?,
    )
}

/// Whether the client of `conn` presented a certificate. Only one the verifier
/// accepted gets this far: any other ended the handshake.
pub fn presented(conn: &ServerConnection) -> bool {
    conn.peer_certificates().is_some_and(|c| !c.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::crypto::ring::sign::any_supported_type;
    use rustls::pki_types::{PrivateKeyDer, ServerName};
    use rustls::server::ResolvesServerCert;
    use rustls::sign::{CertifiedKey, SingleCertAndKey};
    use rustls::{ClientConfig, ServerConfig};
    use tokio::io::{duplex, AsyncReadExt, AsyncWriteExt};
    use tokio_rustls::{TlsAcceptor, TlsConnector};

    /// A server certificate for `localhost`, as the entrance's resolver and as
    /// the root a client trusts.
    fn server() -> (Arc<dyn ResolvesServerCert>, RootCertStore) {
        let ck = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        let key = PrivateKeyDer::from_pem_slice(ck.signing_key.serialize_pem().as_bytes()).unwrap();
        let signer = any_supported_type(&key).unwrap();
        let mut roots = RootCertStore::empty();
        roots.add(ck.cert.der().clone()).unwrap();
        let resolver: Arc<dyn ResolvesServerCert> = Arc::new(SingleCertAndKey::from(
            CertifiedKey::new(vec![ck.cert.der().clone()], signer),
        ));
        (resolver, roots)
    }

    /// Handshake a client presenting `client` (certificate and key PEM, or
    /// none) with an entrance trusting `ca`; whether the entrance saw a
    /// certificate, or `None` when the handshake failed.
    async fn handshake(ca: &str, client: Option<(&str, &str)>) -> Option<bool> {
        let (resolver, roots) = server();
        let provider = Arc::new(default_provider());
        let server_cfg = ServerConfig::builder_with_provider(provider.clone())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_client_cert_verifier(trusting(ca.as_bytes()).unwrap())
            .with_cert_resolver(resolver);
        let builder = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(roots);
        let client_cfg = match client {
            Some((cert, key)) => builder
                .with_client_auth_cert(
                    CertificateDer::pem_slice_iter(cert.as_bytes())
                        .map(Result::unwrap)
                        .collect(),
                    PrivateKeyDer::from_pem_slice(key.as_bytes()).unwrap(),
                )
                .unwrap(),
            None => builder.with_no_client_auth(),
        };
        let (a, b) = duplex(64 * 1024);
        let accept = tokio::spawn(async move {
            let mut tls = TlsAcceptor::from(Arc::new(server_cfg))
                .accept(a)
                .await
                .ok()?;
            let seen = presented(tls.get_ref().1);
            let mut byte = [0u8; 1];
            tls.read_exact(&mut byte).await.ok()?;
            Some(seen)
        });
        let connect = async move {
            let name = ServerName::try_from("localhost").unwrap();
            let mut tls = TlsConnector::from(Arc::new(client_cfg))
                .connect(name, b)
                .await
                .ok()?;
            tls.write_all(b"x").await.ok()?;
            tls.flush().await.ok()?;
            Some(tls)
        };
        let _held = connect.await;
        accept.await.unwrap()
    }

    /// **Cloudflare's certificate, signed by the estate's CA, is seen; a client
    /// with none is still served, unmarked; one signed by another CA is
    /// refused at the handshake.**
    #[tokio::test]
    async fn only_the_estates_certificate_marks_a_connection() {
        let ours = make(OffsetDateTime::now_utc()).unwrap();
        let theirs = make(OffsetDateTime::now_utc()).unwrap();
        assert_eq!(
            handshake(&ours.ca, Some((&ours.client, &ours.client_key))).await,
            Some(true)
        );
        assert_eq!(handshake(&ours.ca, None).await, Some(false));
        assert_eq!(
            handshake(&ours.ca, Some((&theirs.client, &theirs.client_key))).await,
            None
        );
    }

    /// The files are written once, and never over ones already there.
    #[test]
    fn the_files_are_written_once() {
        let dir = std::env::temp_dir().join(format!("origin-pull-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        create(&dir).unwrap();
        for name in [CA_FILE, CA_KEY_FILE, CLIENT_FILE, CLIENT_KEY_FILE] {
            let text = fs::read_to_string(dir.join(name)).unwrap();
            assert!(text.starts_with("-----BEGIN "), "{name}");
        }
        verifier(&dir.join(CA_FILE)).unwrap();
        assert!(create(&dir).is_err(), "refused over files already there");
        let _ = fs::remove_dir_all(&dir);
    }

    /// A CA file that holds no certificate is refused.
    #[test]
    fn a_ca_file_with_no_certificate_is_refused() {
        assert!(trusting(b"not a certificate").is_err());
    }
}
