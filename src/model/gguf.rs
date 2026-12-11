use anyhow::{anyhow, Context, Result};
use memmap2::{Mmap, MmapOptions};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q5_0 = 6,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    BF16 = 30,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            6 => Self::Q5_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            30 => Self::BF16,
            other => Self::Unknown(other),
        }
    }

    pub fn block_size_and_bytes(self) -> Result<(usize, usize)> {
        match self {
            Self::F32 => Ok((1, 4)),
            Self::F16 | Self::BF16 => Ok((1, 2)),
            Self::Q4_0 => Ok((32, 18)),
            Self::Q5_0 => Ok((32, 22)),
            Self::Q8_0 => Ok((32, 34)),
            Self::Q4K => Ok((256, 144)),
            Self::Q5K => Ok((256, 176)),
            Self::Q6K => Ok((256, 210)),
            Self::Unknown(t) => Err(anyhow!("Unsupported GGML tensor type id {t}")),
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u32(&self) -> Result<u32> {
        match *self {
            Self::U32(v) => Ok(v),
            Self::I32(v) => Ok(v as u32),
            Self::U64(v) => Ok(v as u32),
            Self::I64(v) => Ok(v as u32),
            _ => Err(anyhow!("Expected integer GGUF value, got {:?}", self)),
        }
    }

    pub fn as_u64(&self) -> Result<u64> {
        match *self {
            Self::U64(v) => Ok(v),
            Self::I64(v) => Ok(v as u64),
            Self::U32(v) => Ok(v as u64),
            Self::I32(v) => Ok(v as u64),
            _ => Err(anyhow!("Expected u64 GGUF value, got {:?}", self)),
        }
    }

    pub fn as_f32(&self) -> Result<f32> {
        match *self {
            Self::F32(v) => Ok(v),
            Self::F64(v) => Ok(v as f32),
            _ => Err(anyhow!("Expected float GGUF value, got {:?}", self)),
        }
    }

    pub fn as_str(&self) -> Result<&str> {
        match self {
            Self::String(s) => Ok(s.as_str()),
            _ => Err(anyhow!("Expected string GGUF value")),
        }
    }

    pub fn as_u64_vec(&self) -> Result<Vec<u64>> {
        match self {
            Self::Array(arr) => arr.iter().map(|v| v.as_u64()).collect(),
            _ => Err(anyhow!("Expected u64 array GGUF value")),
        }
    }

    pub fn as_u32_vec(&self) -> Result<Vec<u32>> {
        match self {
            Self::Array(arr) => arr.iter().map(|v| v.as_u32()).collect(),
            _ => Err(anyhow!("Expected u32 array GGUF value")),
        }
    }

    pub fn as_bool_vec(&self) -> Result<Vec<bool>> {
        match self {
            Self::Array(arr) => arr
                .iter()
                .map(|v| match v {
                    Self::Bool(b) => Ok(*b),
                    _ => Err(anyhow!("Expected bool element in array")),
                })
                .collect(),
            _ => Err(anyhow!("Expected bool array GGUF value")),
        }
    }

    pub fn as_string_vec(&self) -> Result<Vec<String>> {
        match self {
            Self::Array(arr) => arr.iter().map(|v| Ok(v.as_str()?.to_owned())).collect(),
            _ => Err(anyhow!("Expected string array GGUF value")),
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dims in inner-to-outer order: `[ne0, ne1, ne2, ...]`
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Byte offset relative to `data_offset`
    pub rel_offset: u64,
    pub byte_len: usize,
}

pub struct GgufFile {
    file: File,
    file_size: u64,
    full_mmap: Option<Mmap>,
    slim_mmaps: HashMap<String, Mmap>,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub data_offset: u64,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(anyhow!("Unexpected EOF in GGUF at offset {}", self.pos));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn read_u8(&mut self) -> Result<u8> { Ok(self.read_bytes(1)?[0]) }
    fn read_i8(&mut self) -> Result<i8> { Ok(self.read_u8()? as i8) }
    fn read_u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn read_i16(&mut self) -> Result<i16> { Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn read_u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn read_i32(&mut self) -> Result<i32> { Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn read_u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn read_i64(&mut self) -> Result<i64> { Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn read_f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn read_f64(&mut self) -> Result<f64> { Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
    fn read_value(&mut self, vtype: u32) -> Result<GgufValue> {
        Ok(match vtype {
            0 => GgufValue::U8(self.read_u8()?),
            1 => GgufValue::I8(self.read_i8()?),
            2 => GgufValue::U16(self.read_u16()?),
            3 => GgufValue::I16(self.read_i16()?),
            4 => GgufValue::U32(self.read_u32()?),
            5 => GgufValue::I32(self.read_i32()?),
            6 => GgufValue::F32(self.read_f32()?),
            7 => GgufValue::Bool(self.read_u8()? != 0),
            8 => GgufValue::String(self.read_string()?),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                let mut v = Vec::with_capacity(len);
                for _ in 0..len {
                    v.push(self.read_value(elem_type)?);
                }
                GgufValue::Array(v)
            }
            10 => GgufValue::U64(self.read_u64()?),
            11 => GgufValue::I64(self.read_i64()?),
            12 => GgufValue::F64(self.read_f64()?),
            other => return Err(anyhow!("Unknown GGUF metadata value type {other}")),
        })
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path.as_ref())
            .with_context(|| format!("Failed to open GGUF file {}", path.as_ref().display()))?;
        let mmap = unsafe { Mmap::map(&file).context("Failed to mmap GGUF file")? };

        let mut cur = Cursor { buf: &mmap, pos: 0 };
        let magic = cur.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err(anyhow!("Invalid GGUF magic: {:?}", magic));
        }
        let version = cur.read_u32()?;
        if version < 2 || version > 3 {
            return Err(anyhow!("Unsupported GGUF version {version}"));
        }
        let tensor_count = cur.read_u64()? as usize;
        let kv_count = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64().ok())
            .unwrap_or(32) as usize;

        let mut tensors = HashMap::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            let mut n_elems: usize = 1;
            for _ in 0..n_dims {
                let d = cur.read_u64()?;
                dims.push(d);
                n_elems *= d as usize;
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?);
            let rel_offset = cur.read_u64()?;
            let byte_len = match ggml_type.block_size_and_bytes() {
                Ok((bs, bb)) => (n_elems / bs) * bb,
                Err(_) => 0,
            };
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    rel_offset,
                    byte_len,
                },
            );
        }

        let data_offset = (((cur.pos + alignment - 1) / alignment) * alignment) as u64;

        let file_size = mmap.len() as u64;
        Ok(Self {
            file,
            file_size,
            full_mmap: Some(mmap),
            slim_mmaps: HashMap::new(),
            metadata,
            tensors,
            data_offset,
        })
    }

    /// Release the full-file GGUF mmap after GPU weight repacking and retain only narrow
    /// per-tensor mappings for runtime CPU lookup tables (e.g. `token_embd.weight` and
    /// `per_layer_token_embd.weight`). On Windows UMA systems this immediately frees ~21.5 GiB
    /// of dead repacked weight pages from the process Working Set so OS RAM stays healthy.
    pub fn shrink_to_runtime_tensors(&mut self, keep_names: &[&str]) -> Result<u64> {
        if self.full_mmap.is_none() {
            return Ok(0);
        }
        let mut kept_bytes = 0u64;
        let mut slim = HashMap::with_capacity(keep_names.len());
        for &name in keep_names {
            if let Some(info) = self.tensors.get(name) {
                let start = self.data_offset + info.rel_offset;
                let end = start + info.byte_len as u64;
                if end > self.file_size {
                    return Err(anyhow!(
                        "Tensor '{name}' range [{start}..{end}] exceeds file size {}",
                        self.file_size
                    ));
                }
                let sub = unsafe {
                    MmapOptions::new()
                        .offset(start)
                        .len(info.byte_len)
                        .map(&self.file)
                        .with_context(|| format!("Failed to sub-mmap runtime tensor '{name}'"))?
                };
                kept_bytes += info.byte_len as u64;
                slim.insert(name.to_string(), sub);
            }
        }
        self.slim_mmaps = slim;
        self.full_mmap = None; // UnmapViewOfFile: drops dead weight pages from Working Set!
        Ok(self.file_size.saturating_sub(kept_bytes))
    }

    pub fn meta(&self, key: &str) -> Result<&GgufValue> {
        self.metadata
            .get(key)
            .ok_or_else(|| anyhow!("Missing GGUF metadata key '{key}'"))
    }

    pub fn file_size_bytes(&self) -> u64 {
        self.file_size
    }

    pub fn quantization_label(&self) -> String {
        let ftype = self
            .meta("general.file_type")
            .and_then(|v| v.as_u32())
            .unwrap_or(15);
        match ftype {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            7 => "Q8_0",
            10 => "Q2_K",
            11 => "Q3_K_S",
            12 => "Q3_K_M",
            13 => "Q3_K_L",
            14 => "Q4_K_S",
            15 => "Q4_K_M",
            16 => "Q5_K_S",
            17 => "Q5_K_M",
            18 => "Q6_K",
            32 => "BF16",
            _ => "Q4_K_M",
        }
        .to_string()
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("Missing GGUF tensor '{name}'"))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let info = self.tensor_info(name)?;
        if let Some(sub) = self.slim_mmaps.get(name) {
            return Ok((info, &sub[..]));
        }
        let mmap = self
            .full_mmap
            .as_ref()
            .ok_or_else(|| anyhow!("GGUF tensor '{name}' was released after GPU upload"))?;
        let start = (self.data_offset + info.rel_offset) as usize;
        let end = start + info.byte_len;
        if end > mmap.len() {
            return Err(anyhow!(
                "Tensor '{name}' range [{start}..{end}] exceeds file size {}",
                mmap.len()
            ));
        }
        Ok((info, &mmap[start..end]))
    }

    /// Zero-copy slice for a single row of a 2D embedding table `[ne0, ne1]` (e.g. token_embd or 14 GB PLE!).
    pub fn tensor_row_bytes(&self, info: &TensorInfo, row: usize) -> Result<&[u8]> {
        let ne0 = info.dims[0] as usize;
        let (bs, bb) = info.ggml_type.block_size_and_bytes()?;
        let row_bytes = (ne0 / bs) * bb;
        if let Some(sub) = self.slim_mmaps.get(&info.name) {
            let off = row * row_bytes;
            return Ok(&sub[off..off + row_bytes]);
        }
        let mmap = self
            .full_mmap
            .as_ref()
            .ok_or_else(|| anyhow!("GGUF tensor '{}' was released after GPU upload", info.name))?;
        let start = (self.data_offset + info.rel_offset) as usize + row * row_bytes;
        Ok(&mmap[start..start + row_bytes])
    }
}
