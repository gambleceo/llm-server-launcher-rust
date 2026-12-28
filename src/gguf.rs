//! Minimal GGUF reader: the header only, never the weights.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::Path;

/// Longer arrays (token lists) are skipped, not stored.
const KEEP_ITEMS: u64 = 64;
const MAX_STRING: u64 = 64 << 20;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    List(Vec<Value>),
    /// An array too long to keep.
    Skipped,
}

impl Value {
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(n) => Some(*n),
            Value::Bool(b) => Some(i64::from(*b)),
            Value::List(items) => items.iter().filter_map(Value::as_int).max(),
            _ => None,
        }
    }

    pub fn as_float(&self) -> Option<f64> {
        match self {
            Value::Float(x) => Some(*x),
            Value::Int(n) => Some(*n as f64),
            _ => None,
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            Value::Text(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Format(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof => write!(f, "файл обрывается"),
            Error::Io(e) => write!(f, "{e}"),
            Error::Format(s) => write!(f, "{s}"),
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

fn bad(text: impl Into<String>) -> Error {
    Error::Format(text.into())
}

struct Reader(BufReader<File>);

impl Reader {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let mut buf = [0; N];
        self.0.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn skip(&mut self, n: u64) -> Result<(), Error> {
        let n = i64::try_from(n).map_err(|_| bad("неверная длина поля"))?;
        Ok(self.0.seek_relative(n)?)
    }

    fn string(&mut self) -> Result<String, Error> {
        let len = self.u64()?;
        if len > MAX_STRING {
            return Err(bad("неверная длина строки"));
        }
        let mut buf = vec![0; len as usize];
        self.0.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn value(&mut self, kind: u32) -> Result<Value, Error> {
        Ok(match kind {
            0 => Value::Int(self.bytes::<1>()?[0].into()),
            1 => Value::Int(i8::from_le_bytes(self.bytes()?).into()),
            2 => Value::Int(u16::from_le_bytes(self.bytes()?).into()),
            3 => Value::Int(i16::from_le_bytes(self.bytes()?).into()),
            4 => Value::Int(self.u32()?.into()),
            5 => Value::Int(i32::from_le_bytes(self.bytes()?).into()),
            6 => Value::Float(f32::from_le_bytes(self.bytes()?).into()),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => Value::Text(self.string()?),
            9 => self.array()?,
            10 => Value::Int(i64::try_from(self.u64()?).unwrap_or(i64::MAX)),
            11 => Value::Int(i64::from_le_bytes(self.bytes()?)),
            12 => Value::Float(f64::from_le_bytes(self.bytes()?)),
            _ => return Err(bad(format!("неизвестный тип поля {kind}"))),
        })
    }

    fn array(&mut self) -> Result<Value, Error> {
        let (kind, count) = (self.u32()?, self.u64()?);
        if kind == 9 {
            return Err(bad("вложенные массивы не поддерживаются"));
        }
        if count <= KEEP_ITEMS {
            return Ok(Value::List((0..count).map(|_| self.value(kind)).collect::<Result<_, _>>()?));
        }
        let size: u64 = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..count {
                    let len = self.u64()?;
                    self.skip(len)?;
                }
                return Ok(Value::Skipped);
            }
            _ => return Err(bad(format!("неизвестный тип поля {kind}"))),
        };
        self.skip(count.checked_mul(size).ok_or_else(|| bad("неверная длина поля"))?)?;
        Ok(Value::Skipped)
    }
}

/// Opens a GGUF file and reads its key/value header. Returns the reader at the tensor list, and the number of tensors.
fn open(path: &Path) -> Result<(Reader, u64, HashMap<String, Value>), Error> {
    let mut r = Reader(BufReader::with_capacity(1 << 16, File::open(path)?));
    if &r.bytes::<4>()? != b"GGUF" {
        return Err(bad("это не GGUF"));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(bad(format!("версия GGUF {version} не поддерживается")));
    }
    let tensors = r.u64()?;
    let count = r.u64()?;
    let mut meta = HashMap::new();
    for _ in 0..count {
        let key = r.string()?;
        let kind = r.u32()?;
        meta.insert(key, r.value(kind)?);
    }
    Ok((r, tensors, meta))
}

/// Reads the key/value header of a GGUF file.
pub fn read_metadata(path: &Path) -> Result<HashMap<String, Value>, Error> {
    Ok(open(path)?.2)
}

/// Bytes of the lookup tables in this file (token and n-gram embeddings). llama.cpp keeps them in RAM or on the disk
/// wherever the layers go, so they take no video memory.
pub fn table_bytes(path: &Path) -> Result<u64, Error> {
    let (mut r, count, meta) = open(path)?;
    let mut tensors = Vec::new();
    for _ in 0..count {
        let name = r.string()?;
        let dims = r.u32()?;
        r.skip(u64::from(dims) * 8 + 4)?; // the shape and the type
        tensors.push((r.u64()?, name));
    }
    let align = meta.get("general.alignment").and_then(Value::as_int).and_then(|n| u64::try_from(n).ok()).unwrap_or(32).max(1);
    let data = r.0.stream_position()?.next_multiple_of(align);
    let end = r.0.get_ref().metadata()?.len().saturating_sub(data);
    tensors.sort();
    // without its own output matrix the model multiplies by the token embedding, and that copy is in video memory
    let own_output = tensors.iter().any(|(_, name)| name == "output.weight");
    let ends = tensors.iter().skip(1).map(|t| t.0).chain([end]);
    let is_table = |name: &str| name == "per_layer_token_embd.weight" || (name == "token_embd.weight" && own_output);
    Ok(tensors.iter().zip(ends).filter(|((_, name), _)| is_table(name)).map(|((start, _), end)| end.saturating_sub(*start)).sum())
}

/// llama.cpp's general.file_type, for files without a quant in the name.
pub fn file_type_name(id: i64) -> &'static str {
    match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        7 => "Q8_0",
        8 => "Q5_0",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        30 => "IQ4_XS",
        32 => "BF16",
        _ => "",
    }
}
