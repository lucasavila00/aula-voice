//! A small JSON reader for the header of a weight file: objects, arrays, strings, numbers, true,
//! false and null. It refuses deep nesting, so a bad header cannot exhaust the stack.

/// A JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    /// A number: its value if it is a whole number from 0 to 2^32 written in digits only, else None.
    Number(Option<u64>),
    String(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

impl Value {
    /// The value of `key` in an object.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    /// The string, if this is one.
    pub fn as_str(&self) -> Option<&str> {
        if let Value::String(s) = self { Some(s) } else { None }
    }
    /// The items, if this is an array.
    pub fn as_array(&self) -> Option<&[Value]> {
        if let Value::Array(a) = self { Some(a) } else { None }
    }
    /// The number, if it is a whole number from 0 to 2^32.
    pub fn as_count(&self) -> Option<usize> {
        match self {
            Value::Number(Some(n)) => Some(*n as usize),
            _ => None,
        }
    }
}

const DEPTH: usize = 16;

/// Reads one JSON value that fills all of `text` (spaces around it are allowed).
pub fn parse(text: &[u8]) -> Result<Value, String> {
    let mut reader = Reader { text, at: 0 };
    let value = reader.value(0)?;
    reader.space();
    if reader.at != text.len() {
        return Err(format!("unexpected text at byte {}", reader.at));
    }
    Ok(value)
}

struct Reader<'a> {
    text: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn space(&mut self) {
        while matches!(self.text.get(self.at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn peek(&mut self) -> Result<u8, String> {
        self.space();
        self.text.get(self.at).copied().ok_or_else(|| "the text ends too early".to_string())
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        if self.peek()? != byte {
            return Err(format!("expected '{}' at byte {}", byte as char, self.at));
        }
        self.at += 1;
        Ok(())
    }

    fn word(&mut self, word: &str, value: Value) -> Result<Value, String> {
        if self.text[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            Ok(value)
        } else {
            Err(format!("unexpected text at byte {}", self.at))
        }
    }

    fn value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > DEPTH {
            return Err("the JSON is nested too deeply".into());
        }
        match self.peek()? {
            b'{' => {
                self.at += 1;
                let mut fields = Vec::new();
                if self.peek()? == b'}' {
                    self.at += 1;
                    return Ok(Value::Object(fields));
                }
                loop {
                    let key = self.string()?;
                    self.expect(b':')?;
                    fields.push((key, self.value(depth + 1)?));
                    match self.peek()? {
                        b',' => self.at += 1,
                        b'}' => {
                            self.at += 1;
                            return Ok(Value::Object(fields));
                        }
                        _ => return Err(format!("expected ',' or '}}' at byte {}", self.at)),
                    }
                }
            }
            b'[' => {
                self.at += 1;
                let mut items = Vec::new();
                if self.peek()? == b']' {
                    self.at += 1;
                    return Ok(Value::Array(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    match self.peek()? {
                        b',' => self.at += 1,
                        b']' => {
                            self.at += 1;
                            return Ok(Value::Array(items));
                        }
                        _ => return Err(format!("expected ',' or ']' at byte {}", self.at)),
                    }
                }
            }
            b'"' => Ok(Value::String(self.string()?)),
            b't' => self.word("true", Value::Bool(true)),
            b'f' => self.word("false", Value::Bool(false)),
            b'n' => self.word("null", Value::Null),
            _ => self.number(),
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = Vec::new();
        loop {
            let byte = *self.text.get(self.at).ok_or("the text ends inside a string")?;
            self.at += 1;
            match byte {
                b'"' => break,
                b'\\' => {
                    let escape = *self.text.get(self.at).ok_or("the text ends inside a string")?;
                    self.at += 1;
                    match escape {
                        b'"' | b'\\' | b'/' => out.push(escape),
                        b'n' => out.push(b'\n'),
                        b't' => out.push(b'\t'),
                        b'r' => out.push(b'\r'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'u' => {
                            let hex = self
                                .text
                                .get(self.at..self.at + 4)
                                .ok_or("the text ends inside a string")?;
                            let code = u32::from_str_radix(
                                core::str::from_utf8(hex).map_err(|_| "bad \\u escape")?,
                                16,
                            )
                            .map_err(|_| "bad \\u escape")?;
                            self.at += 4;
                            let c = char::from_u32(code).unwrap_or('\u{fffd}');
                            out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                        }
                        _ => return Err(format!("bad escape at byte {}", self.at)),
                    }
                }
                _ => out.push(byte),
            }
        }
        String::from_utf8(out).map_err(|_| "a string is not UTF-8".to_string())
    }

    fn number(&mut self) -> Result<Value, String> {
        let start = self.at;
        while matches!(self.text.get(self.at), Some(b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'))
        {
            self.at += 1;
        }
        // The syntax of a JSON number (RFC 8259); only whole numbers keep their value (no float parse).
        let text = &self.text[start..self.at];
        let digits = |t: &[u8]| !t.is_empty() && t.iter().all(u8::is_ascii_digit);
        let (int, rest) = text.strip_prefix(b"-").unwrap_or(text).split_at(
            text.iter().position(|c| matches!(c, b'.' | b'e' | b'E')).unwrap_or(text.len())
                - usize::from(text.starts_with(b"-")),
        );
        let mut ok = digits(int) && (int == b"0" || int[0] != b'0');
        let mut rest = rest;
        if let Some(r) = rest.strip_prefix(b".") {
            let end = r.iter().position(|c| matches!(c, b'e' | b'E')).unwrap_or(r.len());
            ok &= digits(&r[..end]);
            rest = &r[end..];
        }
        if let Some(r) = rest.strip_prefix(b"e").or_else(|| rest.strip_prefix(b"E")) {
            ok &= digits(r.strip_prefix(b"-").or_else(|| r.strip_prefix(b"+")).unwrap_or(r));
        } else {
            ok &= rest.is_empty();
        }
        if !ok {
            return Err(format!("unexpected text at byte {start}"));
        }
        let whole = (text.len() == int.len() && int.len() <= 10)
            .then(|| int.iter().fold(0u64, |n, d| n * 10 + u64::from(d - b'0')))
            .filter(|&n| n <= 1 << 32);
        Ok(Value::Number(whole))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_header() {
        let v = parse(br#" {"kind": "student", "config": {"vocab": 178, "x": [1, -2.5e3, true, null]}, "s": "a\"\u00e9"} "#).unwrap();
        assert_eq!(v.get("kind").and_then(Value::as_str), Some("student"));
        assert_eq!(
            v.get("config").and_then(|c| c.get("vocab")).and_then(Value::as_count),
            Some(178)
        );
        assert_eq!(v.get("s").and_then(Value::as_str), Some("a\"é"));
        let x = v.get("config").and_then(|c| c.get("x")).and_then(Value::as_array).unwrap();
        assert_eq!(x[0].as_count(), Some(1));
        assert_eq!(x[1].as_count(), None);
        for (text, count) in [
            ("0", Some(0)),
            ("4294967296", Some(1 << 32)),
            ("4294967297", None),
            ("1.0", None),
            ("1e2", None),
            ("-0", None),
            ("99999999999", None),
        ] {
            assert_eq!(parse(text.as_bytes()).unwrap().as_count(), count, "{text}");
        }
    }

    #[test]
    fn refuses_bad_text() {
        for bad in [
            &b""[..],
            b"{",
            b"{\"a\" 1}",
            b"[1,]",
            b"1 2",
            b"\"abc",
            b"tru",
            b"01",
            b"1.",
            b"-",
            b"1e",
            b".5",
            b"1-2",
            &[b'['; 100],
        ] {
            assert!(parse(bad).is_err(), "{:?}", core::str::from_utf8(bad));
        }
    }
}
