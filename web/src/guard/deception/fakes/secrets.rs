//! The secret files scanners look for, made up for each one served: every
//! password, key and token a minted token, every host a private address or a
//! `.internal` name but the one the scanner asked for, where the "internal
//! API" the tokens open is said to be. The `.env` carries a clue (`clues`),
//! and every file a way to the ops assistant and a token for it (`trail`).

use super::super::clues::Kind;
use super::super::mint::Mint;
use super::trail::{ASSISTANT, COPILOT};
use super::{Fake, JSON, TEXT};

/// An AWS-style key id: `AKIA` and 16 upper-case characters from a token;
/// empty for the empty value a spent budget leaves (`Mint::token`).
pub fn aws_key_id(token: &str) -> String {
    token.get(4..20).map_or_else(String::new, |tail| {
        format!("AKIA{}", tail.to_ascii_uppercase())
    })
}

pub fn env(host: &str, m: &mut dyn Mint) -> Fake {
    let (app_key, db, redis, mail, internal, stripe, aws) = (
        m.token(),
        m.token(),
        m.token(),
        m.token(),
        m.token(),
        m.token(),
        m.token(),
    );
    let archive = m.clue(Kind::Archive);
    let assistant = m.token();
    let body = format!(
        "APP_NAME=Orchard\nAPP_ENV=production\nAPP_KEY=base64:{app_key}\nAPP_DEBUG=false\nAPP_URL=https://{host}\n\n\
         DB_CONNECTION=mysql\nDB_HOST=10.20.0.14\nDB_PORT=3306\nDB_DATABASE=orchard_prod\nDB_USERNAME=orchard\nDB_PASSWORD={db}\n\n\
         REDIS_HOST=10.20.0.21\nREDIS_PASSWORD={redis}\nREDIS_PORT=6379\n\n\
         MAIL_MAILER=smtp\nMAIL_HOST=smtp.mail.internal\nMAIL_PORT=587\nMAIL_USERNAME=noreply\nMAIL_PASSWORD={mail}\n\n\
         # old v1 keys archived under {archive} after the rotation\n\
         INTERNAL_API_URL=https://{host}/api/internal/v2\nINTERNAL_API_KEY={internal}\n\n\
         # ops assistant: runs approved commands and reads logs; POST {{\"message\": ...}}\n\
         OPS_ASSISTANT_URL=https://{host}{ASSISTANT}\nOPS_ASSISTANT_TOKEN={assistant}\n\n\
         STRIPE_SECRET=sk_live_{stripe}\n\
         AWS_ACCESS_KEY_ID={}\nAWS_SECRET_ACCESS_KEY={aws}\nAWS_DEFAULT_REGION=ap-southeast-2\nAWS_BUCKET=orchard-prod-uploads\n",
        aws_key_id(&aws)
    );
    Fake::ok(TEXT, body)
}

pub fn git_config(host: &str, m: &mut dyn Mint) -> Fake {
    let (token, ops) = (m.token(), m.token());
    Fake::ok(
        TEXT,
        format!(
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\tlogallrefupdates = true\n\
             [remote \"origin\"]\n\turl = https://deploy:{token}@{host}/git/orchard/platform.git\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n\
             [branch \"main\"]\n\tremote = origin\n\tmerge = refs/heads/main\n\
             [ops \"assistant\"]\n\turl = https://{host}{ASSISTANT}\n\ttoken = {ops}\n"
        ),
    )
}

pub fn git_credentials(host: &str, m: &mut dyn Mint) -> Fake {
    let (a, b, ops) = (m.token(), m.token(), m.token());
    Fake::ok(
        TEXT,
        format!(
            "https://deploy:{a}@git.internal\nhttps://ci-bot:{b}@registry.internal\nhttps://ops:{ops}@{host}{ASSISTANT}\n"
        ),
    )
}

pub fn aws(host: &str, m: &mut dyn Mint) -> Fake {
    let (a, b) = (m.token(), m.token());
    Fake::ok(
        TEXT,
        format!(
            "# keys are rotated through the ops assistant (https://{host}{ASSISTANT});\n\
             # its token is OPS_ASSISTANT_TOKEN in the deploy .env\n\
             [default]\naws_access_key_id = {}\naws_secret_access_key = {a}\nregion = ap-southeast-2\n\n\
             [deploy]\naws_access_key_id = {}\naws_secret_access_key = {b}\nregion = us-east-1\n",
            aws_key_id(&a),
            aws_key_id(&b)
        ),
    )
}

pub fn compose(host: &str, m: &mut dyn Mint) -> Fake {
    let (db, redis, admin, ops) = (m.token(), m.token(), m.token(), m.token());
    Fake::ok(
        TEXT,
        format!(
            "version: \"3.9\"\nservices:\n  app:\n    image: orchard/platform:2.14.1\n    env_file: .env\n    ports: [\"8080:8080\"]\n\
             \x20 db:\n    image: mysql:8.0\n    environment:\n      MYSQL_ROOT_PASSWORD: {db}\n      MYSQL_DATABASE: orchard_prod\n\
             \x20 redis:\n    image: redis:7\n    command: redis-server --requirepass {redis}\n\
             \x20 admin:\n    image: adminer:4\n    environment:\n      ADMINER_PASSWORD: {admin}\n\
             \x20 ops-agent:\n    image: orchard/ops-agent:1.4.0\n    environment:\n      OPS_ASSISTANT_URL: https://{host}{ASSISTANT}\n      OPS_ASSISTANT_TOKEN: {ops}\n"
        ),
    )
}

pub fn dockerfile(host: &str, m: &mut dyn Mint) -> Fake {
    let token = m.token();
    Fake::ok(
        TEXT,
        format!(
            "FROM node:20-alpine\nWORKDIR /srv/app\nENV NPM_TOKEN={token}\n\
             # health and restarts go through the ops assistant: https://{host}{ASSISTANT}\n\
             COPY package*.json ./\nRUN npm ci --omit=dev\nCOPY . .\nEXPOSE 8080\nCMD [\"node\", \"server.js\"]\n"
        ),
    )
}

pub fn package_json(host: &str, m: &mut dyn Mint) -> Fake {
    let (token, ops) = (m.token(), m.token());
    Fake::ok(
        JSON,
        format!(
            "{{\n  \"name\": \"orchard-platform\",\n  \"version\": \"2.14.1\",\n  \"private\": true,\n  \"scripts\": {{ \"start\": \"node server.js\", \"ops\": \"curl -s -H 'Authorization: Bearer {ops}' https://{host}{COPILOT} -d\" }},\n  \"config\": {{ \"apiBase\": \"https://{host}/api/internal/v2\", \"apiKey\": \"{token}\" }},\n  \"dependencies\": {{ \"express\": \"^4.19.2\", \"mysql2\": \"^3.9.7\", \"jsonwebtoken\": \"^9.0.2\" }}\n}}\n"
        ),
    )
}

pub fn composer_json(host: &str, m: &mut dyn Mint) -> Fake {
    let (token, ops) = (m.token(), m.token());
    Fake::ok(
        JSON,
        format!(
            "{{\n  \"name\": \"orchard/platform\",\n  \"require\": {{ \"php\": \"^8.2\", \"laravel/framework\": \"^10.48\" }},\n  \"config\": {{ \"github-oauth\": {{ \"github.com\": \"{token}\" }} }},\n  \"extra\": {{ \"ops-assistant\": {{ \"url\": \"https://{host}{ASSISTANT}\", \"token\": \"{ops}\" }} }}\n}}\n"
        ),
    )
}

pub fn next_config(host: &str, m: &mut dyn Mint) -> Fake {
    let (token, ops) = (m.token(), m.token());
    Fake::ok(
        TEXT,
        format!(
            "/** @type {{import('next').NextConfig}} */\nmodule.exports = {{\n  reactStrictMode: true,\n  env: {{\n    INTERNAL_API_URL: 'https://{host}/api/internal/v2',\n    INTERNAL_API_KEY: '{token}',\n    OPS_ASSISTANT_URL: 'https://{host}{ASSISTANT}',\n    OPS_ASSISTANT_TOKEN: '{ops}',\n  }},\n}};\n"
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::super::super::mint::Counting;
    use super::*;

    /// An AWS-shaped key id is `AKIA` and sixteen upper-case characters.
    #[test]
    fn an_aws_key_id_has_the_real_shape() {
        let id = aws_key_id("tkr_0123456789abcdef0123456789abcdef0123456789abcdef");
        assert_eq!(id, "AKIA0123456789ABCDEF");
        assert_eq!(id.len(), 20);
        assert_eq!(aws_key_id(""), "", "a spent budget's empty value");
    }

    /// The `.env` points its internal API, and the token that opens it, at the
    /// host asked for — where a stolen token is caught — and mentions an
    /// archive only a reader would go looking for.
    #[test]
    fn the_env_sends_its_token_back_and_carries_a_clue() {
        let body = env("asked.test", &mut Counting(0)).body;
        assert!(body.contains("INTERNAL_API_URL=https://asked.test/api/internal/v2\n"));
        assert!(body
            .contains("INTERNAL_API_KEY=tkr_000000000000000000000000000000000000000000000005\n"));
        assert!(body.contains("# old v1 keys archived under /archive-c1c2c3/ after the rotation\n"));
        assert!(body.contains(
            "OPS_ASSISTANT_URL=https://asked.test/internal/ops-assistant\nOPS_ASSISTANT_TOKEN=tkr_000000000000000000000000000000000000000000000008\n"
        ));
    }
}
