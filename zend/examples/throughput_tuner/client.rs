//! The tuner's calls to one running member: its tunables read and set, and its
//! telemetry read.
//!
//! The tuning API is an admin's, so every request states an admin identity on
//! the forwarded-identity headers a member believes from its own address, and
//! names the member's node so the gateway answers from that card. Run the
//! tuner on the member it tunes.

use anyhow::{bail, Context};
use reqwest::{Client, RequestBuilder};
use serde_json::{json, Value};

use cluster::gateway::NODE_HEADER;

/// Who the tuner speaks as.
pub struct Identity {
    pub user: String,
    pub provider: String,
    pub email: Option<String>,
}

/// One member's API.
pub struct Zend {
    http: Client,
    base: String,
    node: String,
    who: Identity,
}

impl Zend {
    pub fn new(base: &str, node: &str, who: Identity) -> Zend {
        Zend {
            http: Client::new(),
            base: base.trim_end_matches('/').to_string(),
            node: node.to_string(),
            who,
        }
    }

    fn with_headers(&self, rb: RequestBuilder) -> RequestBuilder {
        let rb = rb
            .header("x-tokera-user", &self.who.user)
            .header("x-tokera-provider", &self.who.provider)
            .header(NODE_HEADER, &self.node);
        match &self.who.email {
            Some(e) => rb.header("x-tokera-email", e),
            None => rb,
        }
    }

    async fn json(&self, rb: RequestBuilder, what: &str) -> anyhow::Result<Value> {
        let resp = self
            .with_headers(rb)
            .send()
            .await
            .with_context(|| format!("{what}: no answer"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("{what}: {status}: {body}");
        }
        serde_json::from_str(&body).with_context(|| format!("{what}: not JSON: {body}"))
    }

    /// Every tunable, as `GET /v1/tuning` lists them.
    pub async fn tunables(&self) -> anyhow::Result<Value> {
        let url = format!("{}/v1/tuning", self.base);
        self.json(self.http.get(url), "GET /v1/tuning").await
    }

    /// Set `name` for a resident card to `value`.
    pub async fn set_resident(&self, name: &str, value: f64) -> anyhow::Result<Value> {
        let url = format!("{}/v1/tuning", self.base);
        let body = json!({"name": name, "mode": "resident", "value": value});
        self.json(
            self.http.put(url).json(&body),
            &format!("PUT {name}={value}"),
        )
        .await
    }

    /// The engine's telemetry rows of the last `span_s` seconds.
    pub async fn telemetry(&self, span_s: u64) -> anyhow::Result<Value> {
        let url = format!("{}/v1/telemetry?span_s={span_s}", self.base);
        self.json(self.http.get(url), "GET /v1/telemetry").await
    }

    /// The scheduler's phase rows of the last `span_s` seconds.
    pub async fn phases(&self, span_s: u64) -> anyhow::Result<Value> {
        let url = format!("{}/v1/phases?span_s={span_s}", self.base);
        self.json(self.http.get(url), "GET /v1/phases").await
    }

    /// The member's status, its tenants' reports included.
    pub async fn status(&self) -> anyhow::Result<Value> {
        let url = format!("{}/v1/status", self.base);
        self.json(self.http.get(url), "GET /v1/status").await
    }
}
