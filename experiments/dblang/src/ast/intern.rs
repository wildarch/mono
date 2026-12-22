use std::collections::HashMap;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IStr(u32);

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

        let istr = IStr(u32::try_from(self.data.len()).expect("too many strings"));
        self.data.push(s.to_string());
        self.map.insert(s.to_string(), istr);
        istr
    }
}
