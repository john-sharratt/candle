//! An address block — `a.b.c.d/n` or `x::/n` — and whether an address falls in it.

use std::net::IpAddr;

/// One address block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cidr {
    base: IpAddr,
    bits: u8,
}

impl Cidr {
    /// The block `text` spells; `None` for anything that is not a block.
    pub fn parse(text: &str) -> Option<Cidr> {
        let (addr, bits) = text.split_once('/')?;
        let base: IpAddr = addr.parse().ok()?;
        let bits: u8 = bits.parse().ok()?;
        let width = match base {
            IpAddr::V4(_) => 32,
            IpAddr::V6(_) => 128,
        };
        (bits <= width).then_some(Cidr { base, bits })
    }

    /// The block as it is written: `base/bits`.
    pub fn spelled(&self) -> String {
        format!("{}/{}", self.base, self.bits)
    }

    /// Whether `ip` is in the block. An IPv4 block holds no IPv6 address and
    /// the other way round.
    pub fn contains(&self, ip: IpAddr) -> bool {
        match (self.base, ip) {
            (IpAddr::V4(b), IpAddr::V4(a)) => {
                prefix_eq(u32::from(b) as u128, u32::from(a) as u128, self.bits, 32)
            }
            (IpAddr::V6(b), IpAddr::V6(a)) => {
                prefix_eq(u128::from(b), u128::from(a), self.bits, 128)
            }
            _ => false,
        }
    }
}

/// Whether the top `bits` of two `width`-bit addresses agree.
fn prefix_eq(a: u128, b: u128, bits: u8, width: u32) -> bool {
    if bits == 0 {
        return true;
    }
    let shift = width - bits as u32;
    (a >> shift) == (b >> shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn an_ipv4_block_holds_its_range_and_nothing_past_it() {
        let c = Cidr::parse("162.158.0.0/15").unwrap();
        assert!(c.contains(ip("162.158.0.0")));
        assert!(c.contains(ip("162.159.255.255")));
        assert!(!c.contains(ip("162.160.0.0")));
        assert!(!c.contains(ip("162.157.255.255")));
        assert!(!c.contains(ip("2606:4700::1")));
    }

    #[test]
    fn an_ipv6_block_holds_its_range() {
        let c = Cidr::parse("2606:4700::/32").unwrap();
        assert!(c.contains(ip("2606:4700:10::6816:1")));
        assert!(!c.contains(ip("2606:4701::1")));
        assert!(!c.contains(ip("162.158.0.1")));
    }

    #[test]
    fn the_whole_space_and_a_single_address_are_blocks() {
        assert!(Cidr::parse("0.0.0.0/0").unwrap().contains(ip("8.8.8.8")));
        let one = Cidr::parse("10.0.0.7/32").unwrap();
        assert!(one.contains(ip("10.0.0.7")));
        assert!(!one.contains(ip("10.0.0.8")));
    }

    #[test]
    fn what_is_not_a_block_is_refused() {
        assert_eq!(Cidr::parse("10.0.0.0"), None);
        assert_eq!(Cidr::parse("10.0.0.0/33"), None);
        assert_eq!(Cidr::parse("::/129"), None);
        assert_eq!(Cidr::parse("nope/8"), None);
    }
}
