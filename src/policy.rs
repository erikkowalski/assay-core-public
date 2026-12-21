//! The authorization boundary: decides whether a model request may make a network connection.
//!
//! The rule for this slice: the destination must be an explicit loopback IP address
//! (127.0.0.0/8 or ::1) with a port. The check looks only at the address, never at the
//! model's name, and it never resolves a hostname, so `localhost` is denied on purpose.

use crate::config::{Config, ModelEntry};
use std::net::SocketAddr;

/// The outcome of the authorization check.
#[derive(Debug)]
pub enum Decision<'a> {
    Allow {
        /// The exact address that passed the check. It is the only address ever dialled.
        target: SocketAddr,
        entry: &'a ModelEntry,
    },
    Deny {
        /// What was asked for, for the audit record (may be empty if the model is unknown).
        target: String,
        reason: &'static str,
    },
}

pub fn authorize<'a>(config: &'a Config, model_name: &str) -> Decision<'a> {
    let Some(entry) = config.models.get(model_name) else {
        return Decision::Deny {
            target: String::new(),
            reason: "unknown model",
        };
    };
    // Parsing as SocketAddr accepts only IP-literal forms such as `127.0.0.1:11434`
    // or `[::1]:11434`. A hostname fails here without any DNS lookup.
    let Ok(target) = entry.address.parse::<SocketAddr>() else {
        return Decision::Deny {
            target: entry.address.clone(),
            reason: "address is not an IP:port literal",
        };
    };
    if !target.ip().is_loopback() {
        return Decision::Deny {
            target: entry.address.clone(),
            reason: "address is not loopback",
        };
    }
    if target.port() == 0 {
        return Decision::Deny {
            target: entry.address.clone(),
            reason: "port 0 is not allowed",
        };
    }
    Decision::Allow { target, entry }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn config_with(address: &str) -> Config {
        let mut models = BTreeMap::new();
        models.insert(
            "m".to_owned(),
            ModelEntry {
                address: address.to_owned(),
                path: "/v1/chat/completions".to_owned(),
                model: "x".to_owned(),
            },
        );
        Config {
            audit_log: "unused".into(),
            models,
            source: None,
        }
    }

    fn reason(address: &str) -> Option<&'static str> {
        let config = config_with(address);
        match authorize(&config, "m") {
            Decision::Allow { .. } => None,
            Decision::Deny { reason, .. } => Some(reason),
        }
    }

    #[test]
    fn allows_loopback_ip_literals() {
        assert_eq!(reason("127.0.0.1:11434"), None);
        assert_eq!(reason("127.8.9.10:80"), None);
        assert_eq!(reason("[::1]:11434"), None);
    }

    #[test]
    fn denies_hostnames_without_resolving() {
        assert_eq!(
            reason("localhost:11434"),
            Some("address is not an IP:port literal")
        );
        assert_eq!(
            reason("example.com:443"),
            Some("address is not an IP:port literal")
        );
    }

    #[test]
    fn denies_non_loopback_and_bad_ports() {
        assert_eq!(reason("10.0.0.5:11434"), Some("address is not loopback"));
        assert_eq!(reason("0.0.0.0:11434"), Some("address is not loopback"));
        assert_eq!(
            reason("[::ffff:127.0.0.1]:11434"),
            Some("address is not loopback")
        );
        assert_eq!(
            reason("127.0.0.1"),
            Some("address is not an IP:port literal")
        );
        assert_eq!(reason("127.0.0.1:0"), Some("port 0 is not allowed"));
    }

    #[test]
    fn unknown_model_is_denied() {
        let config = config_with("127.0.0.1:1");
        assert!(matches!(
            authorize(&config, "other"),
            Decision::Deny {
                reason: "unknown model",
                ..
            }
        ));
    }
}
