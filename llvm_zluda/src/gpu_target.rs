use std::ffi::CString;

pub struct Target<'a> {
    pub cpu: &'a str,
    pub isa: u32,
    pub wave64: bool,
    pub features: CString,
    pub flags: [Option<bool>; 2],
}

pub fn parse(id: &str) -> Result<Target<'_>, String> {
    let mut fields = id.split(':');
    let cpu = fields.next().unwrap();
    let digits = cpu.strip_prefix("gfx").ok_or("expected gfx target")?;
    if !(3..=4).contains(&digits.len()) || !digits.is_ascii() {
        return Err(format!("invalid GPU: {id}"));
    }
    let prefix = digits[..digits.len() - 1]
        .parse::<u32>()
        .map_err(|_| "invalid GPU")?;
    let stepping =
        u32::from_str_radix(&digits[digits.len() - 1..], 16).map_err(|_| "invalid stepping")?;
    let wave64 = matches!(cpu, "gfx942" | "gfx950");
    if prefix < 100 && !wave64 {
        return Err(format!("unsupported wave64 target {cpu}"));
    }
    let features = if wave64 {
        String::from("+wavefrontsize64")
    } else {
        String::from("-wavefrontsize64,+cumode")
    };
    let mut flags = [None; 2];
    for field in fields {
        let (i, name) = match field {
            "xnack+" | "xnack-" => (0, "xnack"),
            "sramecc+" | "sramecc-" => (1, "sramecc"),
            _ => return Err(format!("unknown target flag {field}")),
        };
        if flags[i].replace(field.ends_with('+')).is_some() {
            return Err(format!("duplicate {name}"));
        }
    }
    Ok(Target {
        cpu,
        isa: prefix * 100 + stepping,
        wave64,
        flags,
        features: CString::new(features).unwrap(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mi300() {
        let t = parse("gfx942:sramecc+:xnack-").unwrap();
        assert_eq!((t.cpu, t.isa, t.wave64), ("gfx942", 9402, true));
        assert_eq!(t.features.to_bytes(), b"+wavefrontsize64");
        assert_eq!(t.flags, [Some(false), Some(true)]);
        assert!(parse("gfx942").unwrap().wave64);
    }
    #[test]
    fn mi350() {
        let gpu = parse("gfx950:xnack+:sramecc-").unwrap();
        assert!(gpu.wave64);
        assert_eq!(gpu.isa, 9500);
        assert_eq!(gpu.flags, [Some(true), Some(false)]);
    }
    #[test]
    fn radeon() {
        for (id, isa) in [("gfx1030", 10300), ("gfx1100", 11000), ("gfx1201", 12001)] {
            let t = parse(id).unwrap();
            assert_eq!((t.isa, t.wave64), (isa, false));
            assert_eq!(t.features.to_bytes(), b"-wavefrontsize64,+cumode");
        }
    }
    #[test]
    fn reject() {
        for id in [
            "gfx90a",
            "gfx951",
            "gfx942:xnack+:xnack-",
            "gfx942:bad",
            "gfx",
            "942",
        ] {
            assert!(parse(id).is_err());
        }
    }
}
