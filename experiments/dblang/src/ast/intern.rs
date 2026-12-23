use std::collections::HashMap;

use crate::ast::packed::Packed;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IStr(u32);

impl Packed for IStr {
    const SIZE: usize = u32::SIZE;

    fn read(bytes: &[u8]) -> Self {
        IStr(u32::read(bytes))
    }

    fn write(self, out: &mut Vec<u8>) {
        self.0.write(out);
    }
}

/// `None` is stored as `u32::MAX`, which is never the index of a string.
impl Packed for Option<IStr> {
    const SIZE: usize = IStr::SIZE;

    fn read(bytes: &[u8]) -> Self {
        Some(IStr::read(bytes)).filter(|s| s.0 != u32::MAX)
    }

    fn write(self, out: &mut Vec<u8>) {
        self.map_or(u32::MAX, |s| s.0).write(out);
    }
}

pub struct StringInterner {
    // TODO: optimize storage
    data: Vec<String>,
    map: HashMap<String, IStr>,
}

impl StringInterner {
    pub fn new() -> Self {
        StringInterner {
            data: Vec::new(),
            map: HashMap::new(),
        }
    }

    pub fn get_or_intern(&mut self, s: &str) -> IStr {
        if let Some(istr) = self.map.get(s) {
            return *istr;
        }

        let istr = u32::try_from(self.data.len())
            .ok()
            .filter(|&i| i != u32::MAX)
            .map(IStr)
            .expect("too many strings");
        self.data.push(s.to_string());
        self.map.insert(s.to_string(), istr);
        istr
    }

    pub fn get(&self, s: IStr) -> &str {
        &self.data[s.0 as usize]
    }
}
