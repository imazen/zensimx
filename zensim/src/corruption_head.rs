//! **The corruption head** — a gradient-boosted tree ensemble that answers
//! "is this a structural CORRUPTION rather than an honest encode?", and the
//! one owner of the deploy composition that folds its answer into a dial
//! score.
//!
//! Design + pre-registration: `docs/PLAN_CORRHEAD_SERVING_2026-09-06.md`.
//! Record: `benchmarks/corruption_head_serving_2026-09-06.md`.
//! The modelling result this serves:
//! `benchmarks/corruption_head_theories_2026-09-06.md` — on identical
//! features, split and calibration, `HistGradientBoostingClassifier` reads
//! **98.90 % detection / 1.23 % honest FP / 2.38 % near-lossless FP** against
//! the shipped logistic head's 86.01 / 11.37 / 50.00, and needs no dial guard.
//!
//! ## Why this is not a ZNPR bake
//!
//! [`zenpredict`] is frozen at the `zenanalyze-api` contract level, its
//! `Model` is layers-and-activations, and **every** consumer that holds one
//! dispatches through `Predictor::predict` — so a tree smuggled into a
//! `metadata[]` entry behind a plausible identity layer would be silently
//! mis-scored by anything that did not know to look for it. That is the same
//! shape as the `--regime 944` defect in `CLAUDE.md`'s Known Bugs. A distinct
//! `b"ZCTH"` magic makes head-vs-dial confusion a refusal at byte 0 instead.
//!
//! What ZNPR got right is copied rather than re-invented: a magic, a `u16`
//! format version, a `u64` schema hash over the canonical shape, a section
//! table of `(offset, len)`, and a declared-feature-id list so a head obeys
//! the same dense contract as [`crate::declared_feature_ids`].
//!
//! ## Wire format, `ZCTH` v1/v2/v3/v4 (little-endian throughout)
//!
//! Version 2 rounds each declared input to IEEE f32, then widens to f64
//! before standardisation. This binds pixel inference to f32 training tables.
//! Version 1 preserves native input precision. Sections are otherwise identical;
//! the version participates in the schema hash and old readers refuse v2.
//! Versions 1/2 describe native-pyramid Rev1 features. Version 3 also rounds
//! inputs to f32 and binds an explicit formula revision in the header/hash.
//! Version 4 keeps v3 arithmetic and extends the header to 152 bytes. Bytes
//! 120..152 contain SHA-256 of bytes 0..120 followed by bytes 152..EOF; all
//! sections are contiguous after the digest. The digest binds numerical bytes
//! and metadata together. Metadata must contain a header-matching TRAIN
//! admission record, which the qualification owner verifies against pinned
//! files. This digest is an integrity check, not a signature or qualification.
//! Fractional sampling is not described by any of these versions.
//!
//! ```text
//! Header, 120 bytes for v1/v2/v3; 152 bytes for v4
//!    0..4    magic                b"ZCTH"
//!    4..6    format_version  u16  = 1 (native) / 2 (f32) / 3 or 4 (f32 + revision)
//!    6..8    flags           u16  bit0 has_isotonic, bit1 has_scaler
//!    8..16   schema_hash     u64  FNV-1a over the canonical shape descriptor
//!   16..20   caller_input_width u32
//!   20..24   n_declared      u32
//!   24..28   n_trees         u32
//!   28..32   n_nodes         u32
//!   32..40   baseline        f64
//!   40..48   deadband_t      f64  fires when P > t
//!   48..52   clip            f32  standardisation clip, +-clip
//!   52..56   formula_revision u32 = 1..5 for v3/v4; reserved zero for v1/v2
//!   56..64   sec_declared_ids  Section  u16  * n_declared
//!   64..72   sec_scaler_mean   Section  f64  * n_declared
//!   72..80   sec_scaler_scale  Section  f64  * n_declared
//!   80..88   sec_tree_offsets  Section  u32  * (n_trees + 1)
//!   88..96   sec_nodes         Section  Node * n_nodes
//!   96..104  sec_iso_x         Section  f64  * n_knots
//!  104..112  sec_iso_y         Section  f64  * n_knots
//!  112..120  sec_meta          Section  utf8 JSON provenance/admission
//!  120..152  content_sha256             v4 only
//!
//! Node, 32 bytes
//!    0..8    threshold     f64
//!    8..12   left          u32   node index WITHIN this tree's range
//!   12..16   right         u32
//!   16..20   feature_pos   u32   index into sec_declared_ids
//!   20..24   node_flags    u32   bit0 is_leaf, bit1 missing_go_to_left
//!   24..32   value         f64   leaf value (0.0 for an internal node)
//! ```
//!
//! `sec_meta` is provenance only — an evaluator that ignores it still scores
//! correctly.
//!
//! ## The evaluation contract
//!
//! ```text
//! z_j   = clamp((x[declared_ids[j]] - mean[j]) / scale[j], -clip, +clip)
//! raw   = baseline + SUM_over_trees walk(tree, z)
//! p_raw = 1 / (1 + exp(-raw))
//! p     = interp_linear(clamp(p_raw, iso_x[0], iso_x[n-1]); iso_x, iso_y)
//! score = 100 * (1 - p)
//! ```
//!
//! Both the tree walk and the interpolation reproduce their Python
//! counterparts' *arithmetic*, not merely their intent — see
//! [`interp_linear`] for why the bracket choice and the evaluation order are
//! load-bearing rather than stylistic.

/// The magic every `ZCTH` file starts with.
pub const MAGIC: [u8; 4] = *b"ZCTH";
/// The legacy native-input format version, retained for existing writers.
/// The reader also supports f32-rounded v2 and explicitly revision-bound v3.
pub const FORMAT_VERSION: u16 = 1;
const F32_INPUT_VERSION: u16 = 2;
const REVISION_INPUT_VERSION: u16 = 3;
const ADMITTED_INPUT_VERSION: u16 = 4;
const ADMITTED_HEADER_LEN: usize = HEADER_LEN + 32;
/// Header length in bytes; the section table ends here.
const HEADER_LEN: usize = 120;
/// One node's serialized width.
const NODE_LEN: usize = 32;

const FLAG_HAS_ISOTONIC: u16 = 1 << 0;
const FLAG_HAS_SCALER: u16 = 1 << 1;
const NODE_FLAG_LEAF: u32 = 1 << 0;
const NODE_FLAG_MISSING_LEFT: u32 = 1 << 1;

/// Why a `ZCTH` file cannot be loaded, or cannot be applied.
///
/// Every variant names the actionable detail. A refusal that says only
/// "mismatch" is the failure mode `feature_plan::PlanError` exists to avoid,
/// and the same rule applies here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorruptionHeadError {
    /// The first four bytes are not `ZCTH`. Most often a ZNPR dial bake
    /// handed to the head loader by mistake — which is exactly the confusion
    /// the separate magic exists to make impossible.
    BadMagic { got: [u8; 4] },
    /// A format version this build does not read.
    UnsupportedVersion { got: u16, supported: u16 },
    /// The stored schema hash disagrees with the one recomputed from the
    /// file's own shape — the file was edited, truncated or mis-assembled.
    SchemaHashMismatch { stored: u64, computed: u64 },
    /// A section addresses bytes outside the file.
    SectionOutOfRange {
        name: &'static str,
        offset: u32,
        len: u32,
        file_len: usize,
    },
    /// A section's length is not a whole number of its element stride, or the
    /// element count disagrees with the header.
    SectionShape {
        name: &'static str,
        len: u32,
        stride: usize,
        expected_elems: usize,
    },
    /// The file is shorter than its own header.
    Truncated { expected: usize, got: usize },
    /// The caller supplied a feature row of the wrong width. Never scored as
    /// a prefix — the head declares its ids against a specific layout and a
    /// short row would silently gather the wrong slots.
    FeatureLenMismatch { expected: usize, got: usize },
    /// A tree's node graph is not a well-formed binary tree rooted at its
    /// first node: a child index out of range, a cycle, or a non-leaf whose
    /// children are unreachable.
    MalformedTree { tree: u32, detail: &'static str },
    /// A declared feature id lies outside the caller's declared width.
    DeclaredIdOutOfRange { pos: usize, id: u16, width: usize },
    /// The head requires another arithmetic revision or reads slots the
    /// profile's extraction plan does not populate.
    /// Attaching a head must NEVER widen the walk, so this is a refusal, not
    /// a silent upgrade.
    NotServable {
        profile: &'static str,
        detail: String,
    },
}

impl core::fmt::Display for CorruptionHeadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadMagic { got } => write!(
                f,
                "not a ZCTH corruption head: magic {got:?} (a ZNPR dial bake starts with `ZNPR`)"
            ),
            Self::UnsupportedVersion { got, supported } => {
                write!(f, "ZCTH format version {got}; this build reads {supported}")
            }
            Self::SchemaHashMismatch { stored, computed } => write!(
                f,
                "ZCTH schema hash mismatch: file says {stored:#018x}, its own shape hashes to \
                 {computed:#018x}"
            ),
            Self::SectionOutOfRange {
                name,
                offset,
                len,
                file_len,
            } => write!(
                f,
                "ZCTH section `{name}` at {offset}+{len} lies outside the {file_len}-byte file"
            ),
            Self::SectionShape {
                name,
                len,
                stride,
                expected_elems,
            } => write!(
                f,
                "ZCTH section `{name}`: {len} bytes is not {expected_elems} x {stride}"
            ),
            Self::Truncated { expected, got } => {
                write!(f, "ZCTH truncated: need {expected} header bytes, got {got}")
            }
            Self::FeatureLenMismatch { expected, got } => write!(
                f,
                "corruption head expects {expected} caller features, got {got}"
            ),
            Self::MalformedTree { tree, detail } => {
                write!(f, "ZCTH tree {tree}: {detail}")
            }
            Self::DeclaredIdOutOfRange { pos, id, width } => write!(
                f,
                "ZCTH declared id[{pos}] = f{id} is outside the declared caller width {width}"
            ),
            Self::NotServable { profile, detail } => write!(
                f,
                "corruption head is not servable by profile {profile}: {detail}"
            ),
        }
    }
}

impl core::error::Error for CorruptionHeadError {}

/// A `(offset, len)` pair into the file, read from the header's table.
#[derive(Clone, Copy, Debug)]
struct Section {
    offset: u32,
    len: u32,
}

impl Section {
    fn slice<'a>(
        &self,
        bytes: &'a [u8],
        name: &'static str,
    ) -> Result<&'a [u8], CorruptionHeadError> {
        let end = (self.offset as usize)
            .checked_add(self.len as usize)
            .ok_or(CorruptionHeadError::SectionOutOfRange {
                name,
                offset: self.offset,
                len: self.len,
                file_len: bytes.len(),
            })?;
        bytes
            .get(self.offset as usize..end)
            .ok_or(CorruptionHeadError::SectionOutOfRange {
                name,
                offset: self.offset,
                len: self.len,
                file_len: bytes.len(),
            })
    }
}

/// One decision node. `left`/`right` are indices **within the owning tree's
/// node range**, which is what keeps a tree relocatable and makes the
/// bounds check local.
#[derive(Clone, Copy, Debug)]
struct Node {
    threshold: f64,
    left: u32,
    right: u32,
    feature_pos: u32,
    flags: u32,
    value: f64,
}

impl Node {
    #[inline]
    fn is_leaf(&self) -> bool {
        self.flags & NODE_FLAG_LEAF != 0
    }
    #[inline]
    fn missing_go_to_left(&self) -> bool {
        self.flags & NODE_FLAG_MISSING_LEFT != 0
    }
}

/// FNV-1a 64 — the schema hash. Chosen because it is four lines in both
/// Python and Rust with no dependency on either side, so the exporter and
/// the reader cannot drift on the hash they are supposed to agree about.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The common shape descriptor. For v3 the caller appends the four-byte
/// formula revision before hashing; legacy descriptors stay byte-identical.
///
/// Deliberately covers SHAPE and the read set, not the fitted numbers: the
/// hash answers "is this the head I think it is, structurally?", while a
/// changed threshold is a different model that must get a different file, not
/// a corrupted one. Both sides build this from the same field order.
fn schema_descriptor(
    version: u16,
    caller_input_width: u32,
    n_trees: u32,
    n_nodes: u32,
    clip: f32,
    declared_ids: &[u16],
    n_knots: u32,
) -> Vec<u8> {
    let mut d = Vec::with_capacity(26 + declared_ids.len() * 2);
    d.extend_from_slice(&MAGIC);
    d.extend_from_slice(&version.to_le_bytes());
    d.extend_from_slice(&caller_input_width.to_le_bytes());
    d.extend_from_slice(&(declared_ids.len() as u32).to_le_bytes());
    d.extend_from_slice(&n_trees.to_le_bytes());
    d.extend_from_slice(&n_nodes.to_le_bytes());
    d.extend_from_slice(&clip.to_le_bytes());
    for id in declared_ids {
        d.extend_from_slice(&id.to_le_bytes());
    }
    d.extend_from_slice(&n_knots.to_le_bytes());
    d
}

/// **THE deploy composition**, in the dial's SCORE units — one owner, used by
/// the runtime companion and by `bake_verdict` for BOTH head kinds.
///
/// Activate only when `head_score < deadband_score`, then return
/// `min(perceptual, head_score)`. Otherwise pass the perceptual score through
/// unchanged, including equality at the threshold. Both scores are quality
/// oriented (lower is worse). For a tree head, `head_score = 100 * (1 - p)`
/// and the score threshold is `100 * (1 - probability_deadband)`.
///
/// Activation signals an integrity failure, even when the perceptual score
/// is already lower and its number does not change. Callers must not infer
/// activation from score lowering. The head never raises a score and must
/// be calibrated against valid low-quality encodes as well as high-quality
/// ones; severe ordinary compression alone should not activate it.
#[inline]
#[must_use]
pub fn gate_score(perceptual: f64, head_score: f64, deadband_score: f64) -> f64 {
    if head_score < deadband_score {
        perceptual.min(head_score)
    } else {
        perceptual
    }
}

/// A loaded corruption head.
#[derive(Clone, Debug)]
pub struct CorruptionHead {
    round_inputs_to_f32: bool,
    formula_revision: crate::feature_defs::FormulaRevision,
    caller_input_width: usize,
    declared_ids: Vec<u16>,
    mean: Vec<f64>,
    scale: Vec<f64>,
    clip: f64,
    baseline: f64,
    deadband_t: f64,
    /// `tree_offsets[t]..tree_offsets[t + 1]` is tree `t`'s node range.
    tree_offsets: Vec<u32>,
    nodes: Vec<Node>,
    iso_x: Vec<f64>,
    iso_y: Vec<f64>,
    schema_hash: u64,
    meta: String,
    training_admission: Option<String>,
}

fn rd_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}
fn rd_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}
fn rd_u64(b: &[u8], at: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(a)
}
fn rd_f32(b: &[u8], at: usize) -> f32 {
    f32::from_bits(rd_u32(b, at))
}
fn rd_f64(b: &[u8], at: usize) -> f64 {
    f64::from_bits(rd_u64(b, at))
}
fn rd_section(b: &[u8], at: usize) -> Section {
    Section {
        offset: rd_u32(b, at),
        len: rd_u32(b, at + 4),
    }
}

fn read_f64_vec(
    bytes: &[u8],
    sec: Section,
    name: &'static str,
    n: usize,
) -> Result<Vec<f64>, CorruptionHeadError> {
    let raw = sec.slice(bytes, name)?;
    if raw.len() % 8 != 0 || raw.len() / 8 != n {
        return Err(CorruptionHeadError::SectionShape {
            name,
            len: sec.len,
            stride: 8,
            expected_elems: n,
        });
    }
    Ok((0..n).map(|i| rd_f64(raw, i * 8)).collect())
}

impl CorruptionHead {
    /// Parse a `ZCTH` v1, v2 or v3 file.
    ///
    /// Validates the magic, the version, the schema hash, every section's
    /// range and stride, every declared id against the caller width, and every
    /// tree's node graph — so a `CorruptionHead` that exists is one that can
    /// be evaluated without a single further bounds question in the hot loop.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CorruptionHeadError> {
        if bytes.len() < HEADER_LEN {
            return Err(CorruptionHeadError::Truncated {
                expected: HEADER_LEN,
                got: bytes.len(),
            });
        }
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != MAGIC {
            return Err(CorruptionHeadError::BadMagic { got: magic });
        }
        let version = rd_u16(bytes, 4);
        if !matches!(
            version,
            FORMAT_VERSION | F32_INPUT_VERSION | REVISION_INPUT_VERSION | ADMITTED_INPUT_VERSION
        ) {
            return Err(CorruptionHeadError::UnsupportedVersion {
                got: version,
                supported: ADMITTED_INPUT_VERSION,
            });
        }
        if version == ADMITTED_INPUT_VERSION {
            use sha2::{Digest, Sha256};
            if bytes.len() < ADMITTED_HEADER_LEN {
                return Err(CorruptionHeadError::Truncated {
                    expected: ADMITTED_HEADER_LEN,
                    got: bytes.len(),
                });
            }
            let digest = Sha256::new()
                .chain_update(&bytes[..HEADER_LEN])
                .chain_update(&bytes[ADMITTED_HEADER_LEN..])
                .finalize();
            if digest.as_slice() != &bytes[HEADER_LEN..ADMITTED_HEADER_LEN] {
                return Err(CorruptionHeadError::NotServable {
                    profile: "ZCTH",
                    detail: "v4 content/admission SHA-256 mismatch".into(),
                });
            }
            let mut end = ADMITTED_HEADER_LEN;
            for at in (56..120).step_by(8) {
                let sec = rd_section(bytes, at);
                if sec.offset as usize != end {
                    return Err(CorruptionHeadError::NotServable {
                        profile: "ZCTH",
                        detail: "v4 sections must be contiguous after the admission header".into(),
                    });
                }
                end = end
                    .checked_add(sec.len as usize)
                    .ok_or(CorruptionHeadError::Truncated {
                        expected: usize::MAX,
                        got: bytes.len(),
                    })?;
            }
            if end != bytes.len() {
                return Err(CorruptionHeadError::NotServable {
                    profile: "ZCTH",
                    detail: "v4 sections must cover the complete file".into(),
                });
            }
        }
        let revision_field = rd_u32(bytes, 52);
        use crate::feature_defs::FormulaRevision;
        let formula_revision = match (version, revision_field) {
            (FORMAT_VERSION | F32_INPUT_VERSION, 0)
            | (REVISION_INPUT_VERSION | ADMITTED_INPUT_VERSION, 1) => FormulaRevision::Rev1,
            (REVISION_INPUT_VERSION | ADMITTED_INPUT_VERSION, 2) => FormulaRevision::Rev2,
            (REVISION_INPUT_VERSION | ADMITTED_INPUT_VERSION, 3) => FormulaRevision::Rev3,
            (REVISION_INPUT_VERSION | ADMITTED_INPUT_VERSION, 4) => FormulaRevision::Rev4,
            (REVISION_INPUT_VERSION | ADMITTED_INPUT_VERSION, 5) => FormulaRevision::Rev5,
            _ => {
                return Err(CorruptionHeadError::NotServable {
                    profile: "ZCTH",
                    detail: format!(
                        "unsupported formula revision field {revision_field} for format {version}"
                    ),
                });
            }
        };
        let flags = rd_u16(bytes, 6);
        let stored_hash = rd_u64(bytes, 8);
        let caller_input_width = rd_u32(bytes, 16) as usize;
        let n_declared = rd_u32(bytes, 20) as usize;
        let n_trees = rd_u32(bytes, 24) as usize;
        let n_nodes = rd_u32(bytes, 28) as usize;
        let baseline = rd_f64(bytes, 32);
        let deadband_t = rd_f64(bytes, 40);
        let clip = rd_f32(bytes, 48);

        let sec_ids = rd_section(bytes, 56);
        let sec_mean = rd_section(bytes, 64);
        let sec_scale = rd_section(bytes, 72);
        let sec_toff = rd_section(bytes, 80);
        let sec_nodes = rd_section(bytes, 88);
        let sec_iso_x = rd_section(bytes, 96);
        let sec_iso_y = rd_section(bytes, 104);
        let sec_meta = rd_section(bytes, 112);

        if version == ADMITTED_INPUT_VERSION
            && (flags & !(FLAG_HAS_SCALER | FLAG_HAS_ISOTONIC) != 0
                || (flags & FLAG_HAS_SCALER == 0 && (sec_mean.len != 0 || sec_scale.len != 0))
                || (flags & FLAG_HAS_ISOTONIC == 0 && (sec_iso_x.len != 0 || sec_iso_y.len != 0)))
        {
            return Err(CorruptionHeadError::NotServable {
                profile: "ZCTH",
                detail: "v4 flags must describe every scaler/calibration section".into(),
            });
        }

        // declared ids
        let raw_ids = sec_ids.slice(bytes, "declared_ids")?;
        if raw_ids.len() % 2 != 0 || raw_ids.len() / 2 != n_declared {
            return Err(CorruptionHeadError::SectionShape {
                name: "declared_ids",
                len: sec_ids.len,
                stride: 2,
                expected_elems: n_declared,
            });
        }
        let declared_ids: Vec<u16> = (0..n_declared).map(|i| rd_u16(raw_ids, i * 2)).collect();
        for (pos, &id) in declared_ids.iter().enumerate() {
            if usize::from(id) >= caller_input_width {
                return Err(CorruptionHeadError::DeclaredIdOutOfRange {
                    pos,
                    id,
                    width: caller_input_width,
                });
            }
        }

        // scaler. `has_scaler` is honoured so a future tree-only head (trees
        // are scale-invariant when fitted on raw values) needs no dummy
        // identity vectors; today's exporter always writes it.
        let (mean, scale) = if flags & FLAG_HAS_SCALER != 0 {
            (
                read_f64_vec(bytes, sec_mean, "scaler_mean", n_declared)?,
                read_f64_vec(bytes, sec_scale, "scaler_scale", n_declared)?,
            )
        } else {
            (vec![0.0; n_declared], vec![1.0; n_declared])
        };

        // tree offsets
        let raw_toff = sec_toff.slice(bytes, "tree_offsets")?;
        if raw_toff.len() % 4 != 0 || raw_toff.len() / 4 != n_trees.saturating_add(1) {
            return Err(CorruptionHeadError::SectionShape {
                name: "tree_offsets",
                len: sec_toff.len,
                stride: 4,
                expected_elems: n_trees.saturating_add(1),
            });
        }
        let tree_offsets: Vec<u32> = (0..=n_trees).map(|i| rd_u32(raw_toff, i * 4)).collect();

        // nodes
        let raw_nodes = sec_nodes.slice(bytes, "nodes")?;
        if raw_nodes.len() % NODE_LEN != 0 || raw_nodes.len() / NODE_LEN != n_nodes {
            return Err(CorruptionHeadError::SectionShape {
                name: "nodes",
                len: sec_nodes.len,
                stride: NODE_LEN,
                expected_elems: n_nodes,
            });
        }
        let nodes: Vec<Node> = (0..n_nodes)
            .map(|i| {
                let b = i * NODE_LEN;
                Node {
                    threshold: rd_f64(raw_nodes, b),
                    left: rd_u32(raw_nodes, b + 8),
                    right: rd_u32(raw_nodes, b + 12),
                    feature_pos: rd_u32(raw_nodes, b + 16),
                    flags: rd_u32(raw_nodes, b + 20),
                    value: rd_f64(raw_nodes, b + 24),
                }
            })
            .collect();

        // isotonic
        let (iso_x, iso_y) = if flags & FLAG_HAS_ISOTONIC != 0 {
            let nx = sec_iso_x.len as usize / 8;
            let xs = read_f64_vec(bytes, sec_iso_x, "iso_x", nx)?;
            let ys = read_f64_vec(bytes, sec_iso_y, "iso_y", nx)?;
            (xs, ys)
        } else {
            (Vec::new(), Vec::new())
        };

        let meta = core::str::from_utf8(sec_meta.slice(bytes, "meta")?)
            .unwrap_or("")
            .to_string();

        let mut descriptor = schema_descriptor(
            version,
            caller_input_width as u32,
            n_trees as u32,
            n_nodes as u32,
            clip,
            &declared_ids,
            iso_x.len() as u32,
        );
        if matches!(version, REVISION_INPUT_VERSION | ADMITTED_INPUT_VERSION) {
            descriptor.extend_from_slice(&revision_field.to_le_bytes());
        }
        let computed = fnv1a64(&descriptor);
        if computed != stored_hash {
            return Err(CorruptionHeadError::SchemaHashMismatch {
                stored: stored_hash,
                computed,
            });
        }

        let training_admission = if version == ADMITTED_INPUT_VERSION {
            let value: serde_json::Value =
                serde_json::from_str(&meta).map_err(|e| CorruptionHeadError::NotServable {
                    profile: "ZCTH",
                    detail: format!("v4 admission JSON: {e}"),
                })?;
            let record = &value["training_admission"];
            let ids: Vec<_> = declared_ids.iter().map(|&id| usize::from(id)).collect();
            if record["schema"] != "zcth-training-admission-v1"
                || record["formula_revision"] != revision_field
                || record["head_feature_ids"] != serde_json::json!(ids)
                || record["feature_set_id"]
                    .as_str()
                    .and_then(crate::feature_set_id::FeatureSetId::parse)
                    .is_none()
                || record["decoder_era"]
                    .as_str()
                    .is_none_or(|s| s.trim().is_empty())
                || record["training_tables"]
                    .as_array()
                    .is_none_or(Vec::is_empty)
            {
                return Err(CorruptionHeadError::NotServable { profile: "ZCTH", detail: "v4 admission must bind feature IDs, formula revision, decoder era and TRAIN tables".into() });
            }
            Some(record.to_string())
        } else {
            None
        };
        let head = Self {
            round_inputs_to_f32: version != FORMAT_VERSION,
            formula_revision,
            caller_input_width,
            declared_ids,
            mean,
            scale,
            clip: f64::from(clip),
            baseline,
            deadband_t,
            tree_offsets,
            nodes,
            iso_x,
            iso_y,
            schema_hash: stored_hash,
            meta,
            training_admission,
        };
        head.validate_trees()?;
        if version == ADMITTED_INPUT_VERSION {
            head.validate_admitted_numerics()?;
        }
        Ok(head)
    }

    /// The v4 digest proves byte identity, not that its floats can be scored.
    /// Keep legacy parsing/arithmetic unchanged; admitted heads must refuse
    /// malformed numerical contracts before exposing their admission record.
    fn validate_admitted_numerics(&self) -> Result<(), CorruptionHeadError> {
        let valid = self.baseline.is_finite()
            && self.deadband_t.is_finite()
            && (0.0..=1.0).contains(&self.deadband_t)
            && self.clip.is_finite()
            && self.clip >= 0.0
            && self.mean.iter().all(|x| x.is_finite())
            && self.scale.iter().all(|x| x.is_finite() && *x > 0.0)
            && self.nodes.iter().all(|node| {
                node.flags & !(NODE_FLAG_LEAF | NODE_FLAG_MISSING_LEFT) == 0
                    && node.value.is_finite()
                    // sklearn may use infinity to separate missing inputs.
                    && (node.is_leaf() || !node.threshold.is_nan())
            })
            && self
                .iso_x
                .iter()
                .all(|x| x.is_finite() && (0.0..=1.0).contains(x))
            && self
                .iso_y
                .iter()
                .all(|y| y.is_finite() && (0.0..=1.0).contains(y))
            && self.iso_x.windows(2).all(|pair| pair[0] < pair[1])
            && self.iso_y.windows(2).all(|pair| pair[0] <= pair[1])
            && self
                .iso_x
                .windows(2)
                .zip(self.iso_y.windows(2))
                .all(|(xs, ys)| ((ys[1] - ys[0]) / (xs[1] - xs[0])).is_finite());
        if !valid {
            return Err(CorruptionHeadError::NotServable {
                profile: "ZCTH",
                detail: "v4 invalid numerical header/scaler/tree/calibration contract".into(),
            });
        }
        Ok(())
    }

    pub(crate) fn formula_revision(&self) -> crate::feature_defs::FormulaRevision {
        self.formula_revision
    }

    /// Every tree is a well-formed binary tree over its own node range, every
    /// internal node's `feature_pos` is in range, and no walk can cycle.
    ///
    /// Checked ONCE at load so [`Self::probability`] needs no bounds test in
    /// its inner loop, and so a malformed file fails at `from_bytes` rather
    /// than as a wrong number a thousand rows later.
    fn validate_trees(&self) -> Result<(), CorruptionHeadError> {
        let n_declared = self.declared_ids.len();
        for t in 0..self.tree_offsets.len().saturating_sub(1) {
            let lo = self.tree_offsets[t] as usize;
            let hi = self.tree_offsets[t + 1] as usize;
            let tno = t as u32;
            if lo > hi || hi > self.nodes.len() {
                return Err(CorruptionHeadError::MalformedTree {
                    tree: tno,
                    detail: "node range out of bounds",
                });
            }
            if lo == hi {
                return Err(CorruptionHeadError::MalformedTree {
                    tree: tno,
                    detail: "empty tree",
                });
            }
            let span = hi - lo;
            for node in &self.nodes[lo..hi] {
                if node.is_leaf() {
                    continue;
                }
                if node.left as usize >= span || node.right as usize >= span {
                    return Err(CorruptionHeadError::MalformedTree {
                        tree: tno,
                        detail: "child index outside the tree",
                    });
                }
                if node.feature_pos as usize >= n_declared {
                    return Err(CorruptionHeadError::MalformedTree {
                        tree: tno,
                        detail: "feature_pos outside the declared id list",
                    });
                }
            }
            // Acyclicity, cheaply and exactly: a walk from the root can visit
            // at most `span` nodes, so a walk that has not reached a leaf by
            // then contains a cycle. Checked structurally instead — every
            // child index must be strictly greater than its parent's, which
            // is how sklearn emits its node array and is a stronger, O(n)
            // property than "no cycle on the paths we happened to take".
            for (i, node) in self.nodes[lo..hi].iter().enumerate() {
                if node.is_leaf() {
                    continue;
                }
                if (node.left as usize) <= i || (node.right as usize) <= i {
                    return Err(CorruptionHeadError::MalformedTree {
                        tree: tno,
                        detail: "child index does not increase (cycle)",
                    });
                }
            }
        }
        Ok(())
    }

    /// The number of features a caller must supply, in the head's declared
    /// layout. Mirrors `zenpredict::Model::caller_input_width`.
    #[must_use]
    pub fn caller_input_width(&self) -> usize {
        self.caller_input_width
    }

    /// The feature ids the trees actually read, in the order the trees index
    /// them. The dense contract's consumer half, for a head.
    #[must_use]
    pub fn declared_feature_ids(&self) -> &[u16] {
        &self.declared_ids
    }

    /// Number of trees in the ensemble.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.tree_offsets.len().saturating_sub(1)
    }

    /// Total node count across every tree — the size that matters for the
    /// forward cost.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// The schema hash the file carries, already verified against its shape.
    #[must_use]
    pub fn schema_hash(&self) -> u64 {
        self.schema_hash
    }

    /// The provenance JSON blob, verbatim. Never load-bearing for scoring.
    #[must_use]
    pub fn metadata_json(&self) -> &str {
        &self.meta
    }

    /// Content-bound training admission for a v4 companion. Legacy provenance
    /// cannot claim this capability. File/table verification belongs to the
    /// evaluator; a record alone is not scientific or product qualification.
    #[must_use]
    pub fn training_admission_json(&self) -> Option<&str> {
        self.training_admission.as_deref()
    }

    /// The baked deadband in probability units: the head fires when
    /// [`Self::probability`] is strictly greater than this.
    #[must_use]
    pub fn deadband(&self) -> f64 {
        self.deadband_t
    }

    /// The same deadband in the dial's score units, `100 * (1 - deadband())`.
    ///
    /// The two are related by the same expression [`Self::score`] applies to a
    /// probability, so `score(row) < deadband_score()` and
    /// `probability(row) > deadband()` agree on every row rather than
    /// disagreeing by an ulp near the boundary.
    #[must_use]
    pub fn deadband_score(&self) -> f64 {
        100.0 * (1.0 - self.deadband_t)
    }

    /// `P(corrupt)` for one caller-width feature row of `f64`.
    /// Versions 2/3 round declared inputs to f32 before standardisation;
    /// version 1 retains the supplied precision.
    pub fn probability_f64(&self, features: &[f64]) -> Result<f64, CorruptionHeadError> {
        if features.len() != self.caller_input_width {
            return Err(CorruptionHeadError::FeatureLenMismatch {
                expected: self.caller_input_width,
                got: features.len(),
            });
        }
        Ok(self.probability_unchecked(|j| features[usize::from(self.declared_ids[j])]))
    }

    /// `P(corrupt)` for one caller-width feature row of `f32`.
    ///
    /// The `f32` is widened to `f64` before standardisation, which is what the
    /// exporter's own parity harness feeds sklearn, so the two agree on the
    /// same bits rather than on a rounding convention.
    pub fn probability(&self, features: &[f32]) -> Result<f64, CorruptionHeadError> {
        if features.len() != self.caller_input_width {
            return Err(CorruptionHeadError::FeatureLenMismatch {
                expected: self.caller_input_width,
                got: features.len(),
            });
        }
        Ok(self.probability_unchecked(|j| f64::from(features[usize::from(self.declared_ids[j])])))
    }

    /// The head's score in the dial's units, `100 * (1 - P)`.
    pub fn score(&self, features: &[f32]) -> Result<f64, CorruptionHeadError> {
        self.probability(features).map(|p| 100.0 * (1.0 - p))
    }

    /// [`Self::score`] over an `f64` row.
    pub fn score_f64(&self, features: &[f64]) -> Result<f64, CorruptionHeadError> {
        self.probability_f64(features).map(|p| 100.0 * (1.0 - p))
    }

    /// The raw ensemble output before the logistic and the calibration —
    /// `baseline + sum of tree outputs`, i.e. sklearn's `decision_function`.
    ///
    /// Exposed because it is the quantity the parity gate can compare at
    /// **0 ulp**: the tree walk is exact arithmetic, so any difference here is
    /// a real defect, while a difference after `exp` is a libm question.
    pub fn decision_function(&self, features: &[f64]) -> Result<f64, CorruptionHeadError> {
        if features.len() != self.caller_input_width {
            return Err(CorruptionHeadError::FeatureLenMismatch {
                expected: self.caller_input_width,
                got: features.len(),
            });
        }
        Ok(self.raw(|j| features[usize::from(self.declared_ids[j])]))
    }

    fn probability_unchecked(&self, get: impl Fn(usize) -> f64) -> f64 {
        let raw = self.raw(get);
        let p_raw = 1.0 / (1.0 + (-raw).exp());
        if self.iso_x.len() < 2 {
            // A degenerate calibration (0 or 1 knot) is sklearn's
            // "single y, constant prediction" branch; with no knots at all
            // the head is uncalibrated and reports the logistic directly.
            return self.iso_y.first().copied().unwrap_or(p_raw);
        }
        interp_linear(p_raw, &self.iso_x, &self.iso_y)
    }

    /// `baseline + sum of tree outputs`, accumulated **in tree order** —
    /// which is the order `_predict_iterations` adds them in, and f64
    /// addition is not associative, so the order is part of the contract.
    fn raw(&self, get: impl Fn(usize) -> f64) -> f64 {
        // Standardise once into a small scratch rather than per tree: a
        // 228-wide row is 1.8 KiB and every tree re-reads a handful of its
        // lanes, so recomputing per node would dominate the walk.
        let n = self.declared_ids.len();
        let mut z = Vec::with_capacity(n);
        for j in 0..n {
            let input = get(j);
            let input = if self.round_inputs_to_f32 {
                f64::from(input as f32)
            } else {
                input
            };
            let v = (input - self.mean[j]) / self.scale[j];
            z.push(v.clamp(-self.clip, self.clip));
        }
        let mut raw = self.baseline;
        for t in 0..self.n_trees() {
            let lo = self.tree_offsets[t] as usize;
            let hi = self.tree_offsets[t + 1] as usize;
            let tree = &self.nodes[lo..hi];
            let mut node = &tree[0];
            loop {
                if node.is_leaf() {
                    raw += node.value;
                    break;
                }
                let v = z[node.feature_pos as usize];
                // sklearn `_predictor.pyx`: NaN is routed by the node's own
                // flag; otherwise `<=` goes left. Reproduced, not paraphrased.
                let go_left = if v.is_nan() {
                    node.missing_go_to_left()
                } else {
                    v <= node.threshold
                };
                node = if go_left {
                    &tree[node.left as usize]
                } else {
                    &tree[node.right as usize]
                };
            }
        }
        raw
    }
}

/// The head's answer for one comparison, and the score after the gate.
///
/// A struct rather than a bare `f64` because all three parts are load-bearing
/// and reporting only the gated score hides WHY it moved: `fired` is the
/// deadband decision the record quotes, `probability` is the calibrated value,
/// and `gated_score` is what a product would show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CorruptionVerdict {
    /// `P(corrupt)` after the logistic and the isotonic calibration.
    pub probability: f64,
    /// The head's score in the dial's units, `100 * (1 - probability)`.
    pub head_score: f64,
    /// Whether `head_score < head.deadband_score()`. This signals an integrity
    /// failure even if the perceptual score was already lower than the head.
    pub fired: bool,
    /// The perceptual score before the gate — unchanged, kept so a caller can
    /// see the delta without re-reading the result.
    pub perceptual_score: f64,
    /// [`gate_score`] applied: `min(perceptual, head_score)` when fired, else
    /// `perceptual`.
    pub gated_score: f64,
}

impl CorruptionHead {
    /// The full verdict for one caller-width feature row and the perceptual
    /// score that row produced.
    ///
    /// # Errors
    ///
    /// [`CorruptionHeadError::FeatureLenMismatch`] when the row is not the
    /// declared caller width.
    pub fn verdict(
        &self,
        features: &[f64],
        perceptual_score: f64,
    ) -> Result<CorruptionVerdict, CorruptionHeadError> {
        let probability = self.probability_f64(features)?;
        let head_score = 100.0 * (1.0 - probability);
        let deadband_score = self.deadband_score();
        Ok(CorruptionVerdict {
            probability,
            head_score,
            fired: head_score < deadband_score,
            perceptual_score,
            gated_score: gate_score(perceptual_score, head_score, deadband_score),
        })
    }
}

/// sklearn's isotonic evaluation, reproduced arithmetic-for-arithmetic:
/// clip the query to the knot range, then **`np.interp`**.
///
/// Getting here took one wrong turn worth recording, because the wrong answer
/// looked right. `IsotonicRegression._build_f` constructs a
/// `scipy.interpolate.interp1d(kind="linear")`, so the obvious reading is
/// scipy's `_call_linear` — leftmost `searchsorted` bracket, convex-combination
/// evaluation. **That is not the code that runs.** `interp1d.__init__` routes
/// plain `linear` to `_call_linear_np`, which is a one-line call to
/// `np.interp`, and the two disagree:
///
/// * `np.interp` brackets on the **rightmost** `j` with `xs[j] <= t`, so a
///   query exactly ON knot `j` evaluates as `slope * 0 + ys[j]` and returns
///   `ys[j]` **exactly**. The leftmost bracket returns
///   `slope * (xs[j] - xs[j-1]) + ys[j-1]`, which is `ys[j]` in real arithmetic
///   and not always in f64.
/// * `np.interp` uses the **slope** form; `_call_linear` uses the convex
///   combination. MEASURED on a real 90-knot isotonic fit over 25,092 queries
///   (knots, midpoints, uniform draws, both out-of-range ends): the slope form
///   with the rightmost bracket is **bit-identical** to `iso.predict`, and the
///   convex form with the leftmost bracket differs by up to 1.11e-16.
///
/// The NaN retry and the `j == n - 1` short-circuit are `np.interp`'s own, kept
/// because they are the only thing standing between a duplicated end knot and a
/// `0/0`.
fn interp_linear(q: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    // sklearn clips the QUERY to `[X_min_, X_max_]` before interpolating
    // (`IsotonicRegression._transform`), so out-of-range inputs return the
    // endpoint value rather than extrapolating.
    let t = q.clamp(xs[0], xs[n - 1]);
    // The largest `j` with `xs[j] <= t`. `t >= xs[0]` after the clamp, so the
    // partition point is at least 1 and the subtraction cannot underflow.
    let j = xs.partition_point(|&x| x <= t) - 1;
    if j >= n - 1 {
        return ys[n - 1];
    }
    let slope = (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]);
    let r = slope * (t - xs[j]) + ys[j];
    if r.is_nan() {
        let r2 = slope * (t - xs[j + 1]) + ys[j + 1];
        if r2.is_nan() && ys[j] == ys[j + 1] {
            return ys[j];
        }
        return r2;
    }
    r
}

// ── Servability: attaching a head must never widen the walk ──────────────
impl CorruptionHead {
    /// Refuse unless the head's arithmetic revision matches the profile and
    /// every declared id is a slot its extraction plan already populates.
    ///
    /// This is the **"make sure everything can be served"** contract applied
    /// to the head: a head is attachable exactly when the walk that produced
    /// the score it is gating already computed everything the head reads. The
    /// `f0..f227` (basic + peaks) slice the theory lane selected is free at
    /// `ZensimProfile::D`'s `V1PoolsMode::Peaks` walk, which is why that slice
    /// was chosen; a head that reached into `f228..f371` would force
    /// `V1PoolsMode::Full` and silently make D as expensive as B, so it is
    /// refused rather than served.
    #[cfg(feature = "feature-regime-v2")]
    pub fn check_servable_by(
        &self,
        profile: crate::profile::ZensimProfile,
    ) -> Result<(), CorruptionHeadError> {
        self.check_servable_for_profile(profile)
    }

    pub(crate) fn check_servable_for_profile(
        &self,
        profile: crate::profile::ZensimProfile,
    ) -> Result<(), CorruptionHeadError> {
        if profile == crate::profile::ZensimProfile::B {
            return Err(CorruptionHeadError::NotServable {
                profile: profile.name(),
                detail: "corruption head requires another feature revision (RefMoments2)"
                    .to_string(),
            });
        }
        let params = profile.params();
        let config = crate::metric::config_from_params(params, false);
        // A profile the active arithmetic revision refuses cannot serve any
        // head — the walk that would gate the score never runs. Reported as
        // NotServable with the refusal's own wording rather than a bare
        // "mismatch", per this enum's contract.
        crate::metric::check_profile_route(params, &config).map_err(|e| {
            CorruptionHeadError::NotServable {
                profile: profile.name(),
                detail: e.to_string(),
            }
        })?;
        let plan = crate::fold_engine::score_plan(params, &config, true).ok_or_else(|| {
            CorruptionHeadError::NotServable {
                profile: profile.name(),
                detail: "the profile has no derivable extraction plan".to_string(),
            }
        })?;
        if self.formula_revision() != plan.formula_revision() {
            return Err(CorruptionHeadError::NotServable {
                profile: profile.name(),
                detail: "corruption head requires another feature revision".to_string(),
            });
        }
        let want = crate::feature_set_id::SlotSet::from_slots(
            self.declared_ids.iter().map(|&id| usize::from(id)),
        );
        if plan.covers(&want) {
            Ok(())
        } else {
            Err(CorruptionHeadError::NotServable {
                profile: profile.name(),
                detail: format!("head reads {want}; the profile's plan emits {}", plan.emit),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hand-assembled ZCTH file, so the reader is tested against bytes
    /// rather than against the exporter that produced them.
    pub(super) struct Builder {
        pub(super) caller_input_width: u32,
        pub(super) declared_ids: Vec<u16>,
        pub(super) mean: Vec<f64>,
        pub(super) scale: Vec<f64>,
        pub(super) clip: f32,
        pub(super) baseline: f64,
        pub(super) deadband_t: f64,
        pub(super) tree_offsets: Vec<u32>,
        pub(super) nodes: Vec<Node>,
        pub(super) iso_x: Vec<f64>,
        pub(super) iso_y: Vec<f64>,
        pub(super) meta: &'static str,
        revision_field: u32,
    }

    impl Builder {
        pub(super) fn single_stump(feature_id: u16, threshold: f64, lo: f64, hi: f64) -> Self {
            Self {
                caller_input_width: 8,
                declared_ids: vec![feature_id],
                mean: vec![0.0],
                scale: vec![1.0],
                clip: 8.0,
                baseline: 0.0,
                deadband_t: 0.9,
                tree_offsets: vec![0, 3],
                nodes: vec![
                    Node {
                        threshold,
                        left: 1,
                        right: 2,
                        feature_pos: 0,
                        flags: 0,
                        value: 0.0,
                    },
                    Node {
                        threshold: 0.0,
                        left: 0,
                        right: 0,
                        feature_pos: 0,
                        flags: NODE_FLAG_LEAF,
                        value: lo,
                    },
                    Node {
                        threshold: 0.0,
                        left: 0,
                        right: 0,
                        feature_pos: 0,
                        flags: NODE_FLAG_LEAF,
                        value: hi,
                    },
                ],
                iso_x: Vec::new(),
                iso_y: Vec::new(),
                meta: "{}",
                revision_field: 1,
            }
        }

        pub(super) fn build(&self) -> Vec<u8> {
            self.build_version(FORMAT_VERSION)
        }

        fn build_version(&self, version: u16) -> Vec<u8> {
            let header_len = if version == ADMITTED_INPUT_VERSION {
                ADMITTED_HEADER_LEN
            } else {
                HEADER_LEN
            };
            let mut body: Vec<u8> = Vec::new();
            let push = |body: &mut Vec<u8>, data: &[u8]| -> Section {
                let off = header_len + body.len();
                body.extend_from_slice(data);
                Section {
                    offset: off as u32,
                    len: data.len() as u32,
                }
            };
            let ids: Vec<u8> = self
                .declared_ids
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let sec_ids = push(&mut body, &ids);
            let f64s = |v: &[f64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let sec_mean = push(&mut body, &f64s(&self.mean));
            let sec_scale = push(&mut body, &f64s(&self.scale));
            let toff: Vec<u8> = self
                .tree_offsets
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let sec_toff = push(&mut body, &toff);
            let mut nb: Vec<u8> = Vec::new();
            for n in &self.nodes {
                nb.extend_from_slice(&n.threshold.to_le_bytes());
                nb.extend_from_slice(&n.left.to_le_bytes());
                nb.extend_from_slice(&n.right.to_le_bytes());
                nb.extend_from_slice(&n.feature_pos.to_le_bytes());
                nb.extend_from_slice(&n.flags.to_le_bytes());
                nb.extend_from_slice(&n.value.to_le_bytes());
            }
            let sec_nodes = push(&mut body, &nb);
            let sec_ix = push(&mut body, &f64s(&self.iso_x));
            let sec_iy = push(&mut body, &f64s(&self.iso_y));
            let sec_meta = push(&mut body, self.meta.as_bytes());

            let mut flags = FLAG_HAS_SCALER;
            if !self.iso_x.is_empty() {
                flags |= FLAG_HAS_ISOTONIC;
            }
            let mut descriptor = schema_descriptor(
                version,
                self.caller_input_width,
                (self.tree_offsets.len() - 1) as u32,
                self.nodes.len() as u32,
                self.clip,
                &self.declared_ids,
                self.iso_x.len() as u32,
            );
            if matches!(version, REVISION_INPUT_VERSION | ADMITTED_INPUT_VERSION) {
                descriptor.extend_from_slice(&self.revision_field.to_le_bytes());
            }
            let hash = fnv1a64(&descriptor);
            let mut h = vec![0u8; header_len];
            h[0..4].copy_from_slice(&MAGIC);
            h[4..6].copy_from_slice(&version.to_le_bytes());
            h[6..8].copy_from_slice(&flags.to_le_bytes());
            h[8..16].copy_from_slice(&hash.to_le_bytes());
            h[16..20].copy_from_slice(&self.caller_input_width.to_le_bytes());
            h[20..24].copy_from_slice(&(self.declared_ids.len() as u32).to_le_bytes());
            h[24..28].copy_from_slice(&((self.tree_offsets.len() - 1) as u32).to_le_bytes());
            h[28..32].copy_from_slice(&(self.nodes.len() as u32).to_le_bytes());
            h[32..40].copy_from_slice(&self.baseline.to_le_bytes());
            h[40..48].copy_from_slice(&self.deadband_t.to_le_bytes());
            h[48..52].copy_from_slice(&self.clip.to_le_bytes());
            if matches!(version, REVISION_INPUT_VERSION | ADMITTED_INPUT_VERSION) {
                h[52..56].copy_from_slice(&self.revision_field.to_le_bytes());
            }
            for (i, s) in [
                sec_ids, sec_mean, sec_scale, sec_toff, sec_nodes, sec_ix, sec_iy, sec_meta,
            ]
            .iter()
            .enumerate()
            {
                let at = 56 + i * 8;
                h[at..at + 4].copy_from_slice(&s.offset.to_le_bytes());
                h[at + 4..at + 8].copy_from_slice(&s.len.to_le_bytes());
            }
            h.extend_from_slice(&body);
            if version == ADMITTED_INPUT_VERSION {
                use sha2::{Digest, Sha256};
                let digest = Sha256::new()
                    .chain_update(&h[..HEADER_LEN])
                    .chain_update(&h[ADMITTED_HEADER_LEN..])
                    .finalize();
                h[HEADER_LEN..ADMITTED_HEADER_LEN].copy_from_slice(&digest);
            }
            h
        }
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn legacy_tree_rejects_revision_three_base() {
        if !crate::ssim_form::run_at_revision(
            "3",
            "corruption_head::tests::legacy_tree_rejects_revision_three_base",
            "TREE-REVISION-CHECK-RAN",
        ) {
            return;
        }
        {
            let recipe = serde_json::json!({
                "schema_hash":1,"scaler_mean":[0.0],"scaler_scale":[1.0],
                "metadata":[
                    {"key":"zentrain.feature_ids","type":"utf8","text":"13"},
                    {"key":"zentrain.formula_revision","type":"utf8","text":"3"}],
                "layers":[{"in_dim":1,"out_dim":1,"activation":"identity",
                    "dtype":"f32","weights":[-1.0],"biases":[100.0]}]
            });
            let bytes = zenpredict_bake::bake_from_json_str(&recipe.to_string()).unwrap();
            let model = zenpredict::Model::from_bytes(&bytes).unwrap();
            let mut b = Builder::single_stump(13, 0.25, -5.0, 5.0);
            b.caller_input_width = 372;
            let head = CorruptionHead::from_bytes(&b.build()).unwrap();
            let result = crate::BakeScorer::new(&model)
                .unwrap()
                .with_corruption_head(&head, None);
            assert!(result.is_err(), "Rev1 head must not consume Rev3 features");
        }
        println!("TREE-REVISION-CHECK-RAN");
    }

    #[test]
    fn admitted_numerical_contract_refuses_rehashed_unsafe_values() {
        let valid = || {
            let mut b = Builder::single_stump(3, 0.25, -5.0, 5.0);
            b.revision_field = 5;
            b.meta = r#"{"training_admission":{"schema":"zcth-training-admission-v1","formula_revision":5,"head_feature_ids":[3],"feature_set_id":"basic+peaks+v2@w1825/rev5_localwin#36c3f3af","decoder_era":"synthetic","training_tables":[{"role":"TRAIN"}]}}"#;
            b.iso_x = vec![0.0, 1.0];
            b.iso_y = vec![0.0, 1.0];
            b
        };
        let mutations: [fn(&mut Builder); 16] = [
            |b| b.clip = -1.0,
            |b| b.clip = f32::NAN,
            |b| b.clip = f32::INFINITY,
            |b| b.baseline = f64::NAN,
            |b| b.deadband_t = f64::NAN,
            |b| b.deadband_t = 1.1,
            |b| b.mean[0] = f64::NAN,
            |b| b.scale[0] = 0.0,
            |b| b.scale[0] = f64::INFINITY,
            |b| b.nodes[1].value = f64::NAN,
            |b| b.nodes[0].threshold = f64::NAN,
            |b| b.nodes[0].flags = 4,
            |b| b.iso_x[1] = 0.0,
            |b| b.iso_y[0] = f64::NAN,
            |b| b.iso_y = vec![1.0, 0.0],
            |b| b.iso_x[1] = f64::from_bits(1),
        ];
        let head =
            CorruptionHead::from_bytes(&valid().build_version(ADMITTED_INPUT_VERSION)).unwrap();
        assert!(head.probability_f64(&[0.5; 8]).unwrap().is_finite());
        for mutate in mutations {
            let mut b = valid();
            mutate(&mut b);
            // The builder recomputes both schema and content digests. These
            // refusals must come from numerical validation, not stale hashes.
            assert!(matches!(
                CorruptionHead::from_bytes(&b.build_version(ADMITTED_INPUT_VERSION)),
                Err(CorruptionHeadError::NotServable { .. })
            ));
            assert!(CorruptionHead::from_bytes(&b.build_version(REVISION_INPUT_VERSION)).is_ok());
        }
        for flags in [1u16, 2, 7] {
            let mut bytes = valid().build_version(ADMITTED_INPUT_VERSION);
            bytes[6..8].copy_from_slice(&flags.to_le_bytes());
            use sha2::{Digest, Sha256};
            let digest = Sha256::new()
                .chain_update(&bytes[..HEADER_LEN])
                .chain_update(&bytes[ADMITTED_HEADER_LEN..])
                .finalize();
            bytes[HEADER_LEN..ADMITTED_HEADER_LEN].copy_from_slice(&digest);
            assert!(CorruptionHead::from_bytes(&bytes).is_err());
        }
        for at in [20usize, 24, 28] {
            for count in [u32::MAX, 0x8000_0000] {
                let mut bytes = valid().build_version(ADMITTED_INPUT_VERSION);
                bytes[at..at + 4].copy_from_slice(&count.to_le_bytes());
                use sha2::{Digest, Sha256};
                let digest = Sha256::new()
                    .chain_update(&bytes[..HEADER_LEN])
                    .chain_update(&bytes[ADMITTED_HEADER_LEN..])
                    .finalize();
                bytes[HEADER_LEN..ADMITTED_HEADER_LEN].copy_from_slice(&digest);
                // Check counts by division, so even 32-bit loaders refuse
                // before unchecked multiplication or collection/allocation.
                assert!(matches!(
                    CorruptionHead::from_bytes(&bytes),
                    Err(CorruptionHeadError::SectionShape { .. })
                ));
            }
        }
    }

    #[test]
    fn admitted_content_binds_every_model_section_and_never_qualifies_legacy() {
        let mut b = Builder::single_stump(3, 0.25, -5.0, 5.0);
        b.revision_field = 5;
        b.meta = r#"{"training_admission":{"schema":"zcth-training-admission-v1","formula_revision":5,"head_feature_ids":[3],"feature_set_id":"basic+peaks+v2@w1825/rev5_localwin#36c3f3af","decoder_era":"synthetic","training_tables":[{"role":"TRAIN"}]}}"#;
        b.iso_x = vec![0.0, 1.0];
        b.iso_y = vec![0.0, 1.0];
        let bytes = b.build_version(ADMITTED_INPUT_VERSION);
        let head = CorruptionHead::from_bytes(&bytes).unwrap();
        assert!(head.training_admission_json().is_some());
        let legacy = CorruptionHead::from_bytes(&b.build_version(REVISION_INPUT_VERSION)).unwrap();
        assert!(legacy.training_admission_json().is_none());
        for value in [-0.1, 0.25, 0.5] {
            let mut row = [0.0; 8];
            row[3] = value;
            assert_eq!(head.decision_function(&row), legacy.decision_function(&row));
            assert_eq!(head.probability_f64(&row), legacy.probability_f64(&row));
        }
        let mut positions = vec![32, 40, 48, 52, HEADER_LEN];
        positions.extend((56..120).step_by(8).map(|at| rd_u32(&bytes, at) as usize));
        for at in positions {
            let mut changed = bytes.clone();
            changed[at] ^= 1;
            assert!(
                CorruptionHead::from_bytes(&changed).is_err(),
                "unbound byte {at}"
            );
        }
        // Even a rehashed record cannot disagree with the numerical header.
        let mut changed = bytes;
        changed[52..56].copy_from_slice(&4u32.to_le_bytes());
        use sha2::{Digest, Sha256};
        let digest = Sha256::new()
            .chain_update(&changed[..HEADER_LEN])
            .chain_update(&changed[ADMITTED_HEADER_LEN..])
            .finalize();
        changed[HEADER_LEN..ADMITTED_HEADER_LEN].copy_from_slice(&digest);
        assert!(CorruptionHead::from_bytes(&changed).is_err());
        b.meta = r#"{"training_admission":{"schema":"zcth-training-admission-v1","formula_revision":4,"head_feature_ids":[3],"feature_set_id":"basic+peaks+v2@w1825/rev5_localwin#36c3f3af","decoder_era":"synthetic","training_tables":[{"role":"TRAIN"}]}}"#;
        assert!(matches!(
            CorruptionHead::from_bytes(&b.build_version(ADMITTED_INPUT_VERSION)),
            Err(CorruptionHeadError::NotServable { .. })
        ));
        b.meta = "{}";
        assert!(CorruptionHead::from_bytes(&b.build_version(ADMITTED_INPUT_VERSION)).is_err());
    }

    #[test]
    fn explicit_revision_is_validated_and_hash_bound() {
        use crate::feature_defs::FormulaRevision;
        let mut b = Builder::single_stump(3, 0.25, -5.0, 5.0);
        b.mean[0] = 1.0;
        b.scale[0] = 2.0_f64.powi(-24);
        let legacy = CorruptionHead::from_bytes(&b.build_version(F32_INPUT_VERSION)).unwrap();
        for (revision, expected) in [
            (1, FormulaRevision::Rev1),
            (2, FormulaRevision::Rev2),
            (3, FormulaRevision::Rev3),
            (4, FormulaRevision::Rev4),
            (5, FormulaRevision::Rev5),
        ] {
            b.revision_field = revision;
            let bytes = b.build_version(REVISION_INPUT_VERSION);
            let head = CorruptionHead::from_bytes(&bytes).unwrap();
            assert_eq!(head.formula_revision(), expected);
            for value in [1.0, 1.0 + 2.0_f64.powi(-25), 1.0 + 2.0_f64.powi(-23)] {
                let mut row = [0.0; 8];
                row[3] = value;
                assert_eq!(head.decision_function(&row), legacy.decision_function(&row));
            }
            let mut changed = bytes;
            changed[52..56].copy_from_slice(&(revision % 5 + 1).to_le_bytes());
            assert!(matches!(
                CorruptionHead::from_bytes(&changed),
                Err(CorruptionHeadError::SchemaHashMismatch { .. })
            ));
        }
        for invalid in [0, 6, u32::MAX] {
            b.revision_field = invalid;
            assert!(CorruptionHead::from_bytes(&b.build_version(REVISION_INPUT_VERSION)).is_err());
        }
        let mut legacy_bytes = b.build();
        legacy_bytes[52..56].copy_from_slice(&3_u32.to_le_bytes());
        assert!(CorruptionHead::from_bytes(&legacy_bytes).is_err());
    }

    #[cfg(feature = "custom-profiles")]
    fn base_at_revision(revision: u32) -> zenpredict::Model {
        let recipe = serde_json::json!({
            "schema_hash":1,"scaler_mean":[0.0],"scaler_scale":[1.0],
            "metadata":[
                {"key":"zentrain.feature_ids","type":"utf8","text":"13"},
                {"key":"zentrain.formula_revision","type":"utf8","text":revision.to_string()}],
            "layers":[{"in_dim":1,"out_dim":1,"activation":"identity",
                "dtype":"f32","weights":[-0.1],"biases":[-50.0]}]
        });
        let bytes = zenpredict_bake::bake_from_json_str(&recipe.to_string()).unwrap();
        zenpredict::Model::from_bytes(&bytes).unwrap()
    }

    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn companion_only_prepared_at_revision(revision: u32) {
        let src: Vec<_> = (0..96 * 96)
            .map(|i| [(i % 251) as u8, (i % 199) as u8, (i % 127) as u8])
            .collect();
        let dst: Vec<_> = src.iter().map(|p| p.map(|v| v / 2)).collect();
        let rs = crate::RgbSlice::new(&src, 96, 96);
        let ds = crate::RgbSlice::new(&dst, 96, 96);
        let model = |id: usize, weight: f64, bias: f64| {
            let recipe = serde_json::json!({
                "schema_hash":1,"scaler_mean":[0.0],"scaler_scale":[1.0],
                "metadata":[
                    {"key":"zentrain.feature_ids","type":"utf8","text":id.to_string()},
                    {"key":"zentrain.formula_revision","type":"utf8","text":revision.to_string()}],
                "layers":[{"in_dim":1,"out_dim":1,"activation":"identity",
                    "dtype":"f32","weights":[weight],"biases":[bias]}]
            });
            zenpredict::Model::from_bytes(
                &zenpredict_bake::bake_from_json_str(&recipe.to_string()).unwrap(),
            )
            .unwrap()
        };
        let base = model(13, -0.1, 80.0);
        let mut plain = crate::BakeScorer::new(&base).unwrap().with_parallel(false);
        let expected = plain
            .prepare_steering(&rs, 8)
            .unwrap()
            .compute(&ds, None)
            .unwrap();
        assert!(expected.result().score() > 10.0);
        for width in [372, 1825] {
            for active in [false, true] {
                // Only the companion reads peak f159. Inactive control keeps
                // the same read set and checks the detached map probes.
                let mut fixture =
                    Builder::single_stump(159, 0.075, -100.0, if active { 100.0 } else { -100.0 });
                fixture.caller_input_width = width;
                fixture.revision_field = revision;
                let head =
                    CorruptionHead::from_bytes(&fixture.build_version(REVISION_INPUT_VERSION))
                        .unwrap();
                let mut scorer = crate::BakeScorer::new(&base)
                    .unwrap()
                    .with_corruption_head(&head, None)
                    .unwrap()
                    .with_parallel(false);
                let scalar = scorer.compute(&rs, &ds, None).unwrap();
                assert_eq!(scalar.features().len(), width as usize);
                assert!(scalar.features()[159] > 0.075);
                assert_eq!(
                    head.probability_f64(scalar.features()).unwrap() > 0.9,
                    active
                );
                assert_eq!(
                    scalar.score(),
                    if active {
                        0.0
                    } else {
                        expected.result().score()
                    }
                );
                println!(
                    "Rev{revision} caller={width} active={active} f159={}",
                    scalar.features()[159]
                );
                let mut worker = scorer.prepare_steering(&rs, 8).unwrap();
                // Repeated admission verifies restoration after an error.
                for _ in 0..2 {
                    match worker.compute(&ds, None) {
                        Err(crate::ZensimError::CorruptionDetected) => assert!(active),
                        Ok(actual) => {
                            assert!(
                                !active,
                                "active companion accepted at Rev{revision}, width{width}"
                            );
                            assert_eq!(actual.result().features().len(), width as usize);
                            assert_eq!(actual.result().features()[159], scalar.features()[159]);
                            assert_eq!(actual.result().score(), scalar.score());
                            for y in [0, 32, 64] {
                                for x in [0, 32, 64] {
                                    assert_eq!(
                                        actual.refinement_gain(x, y, 32, 32),
                                        expected.refinement_gain(x, y, 32, 32)
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            panic!("unexpected prepared error at Rev{revision}, width{width}: {e}")
                        }
                    }
                }
            }
        }
        // The same missing read affected the historical linear companion.
        let request = crate::research::Request::for_slots(
            crate::feature_set_id::SlotSet::from_slots([13, 159]),
            372,
        );
        let canonical = crate::research::extract(&request, &rs, &ds).unwrap();
        let catcher = model(159, -20.0 / canonical.values()[159], 20.0);
        let mut scorer = crate::BakeScorer::new(&base)
            .unwrap()
            .with_linear_corruption_head(&catcher, 10.0)
            .unwrap()
            .with_parallel(false);
        assert!(scorer.compute(&rs, &ds, None).unwrap().score() < 10.0);
        let mut worker = scorer.prepare_steering(&rs, 8).unwrap();
        assert!(matches!(
            worker.compute(&ds, None),
            Err(crate::ZensimError::CorruptionDetected)
        ));
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn companion_only_prepared_rev1() {
        if !crate::ssim_form::run_at_revision(
            "1",
            "corruption_head::tests::companion_only_prepared_rev1",
            "COMPANION-ONLY-REV1-RAN",
        ) {
            return;
        }
        companion_only_prepared_at_revision(1);
        println!("COMPANION-ONLY-REV1-RAN");
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn companion_only_prepared_rev2() {
        if !crate::ssim_form::run_at_revision(
            "2",
            "corruption_head::tests::companion_only_prepared_rev2",
            "COMPANION-ONLY-REV2-RAN",
        ) {
            return;
        }
        companion_only_prepared_at_revision(2);
        println!("COMPANION-ONLY-REV2-RAN");
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn companion_only_prepared_rev3() {
        if !crate::ssim_form::run_at_revision(
            "3",
            "corruption_head::tests::companion_only_prepared_rev3",
            "COMPANION-ONLY-REV3-RAN",
        ) {
            return;
        }
        companion_only_prepared_at_revision(3);
        println!("COMPANION-ONLY-REV3-RAN");
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn companion_only_prepared_rev4() {
        if !crate::ssim_form::run_at_revision(
            "4",
            "corruption_head::tests::companion_only_prepared_rev4",
            "COMPANION-ONLY-REV4-RAN",
        ) {
            return;
        }
        companion_only_prepared_at_revision(4);
        println!("COMPANION-ONLY-REV4-RAN");
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn companion_only_prepared_rev5() {
        if !crate::ssim_form::run_at_revision(
            "5",
            "corruption_head::tests::companion_only_prepared_rev5",
            "COMPANION-ONLY-REV5-RAN",
        ) {
            return;
        }
        companion_only_prepared_at_revision(5);
        println!("COMPANION-ONLY-REV5-RAN");
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn explicit_tree_rev1_composition() {
        if !crate::ssim_form::run_at_revision(
            "1",
            "corruption_head::tests::explicit_tree_rev1_composition",
            "TREE-REV1-COMPOSITION-RAN",
        ) {
            return;
        }
        tree_composition_at_revision(1);
        println!("TREE-REV1-COMPOSITION-RAN");
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn explicit_tree_rev2_composition() {
        if !crate::ssim_form::run_at_revision(
            "2",
            "corruption_head::tests::explicit_tree_rev2_composition",
            "TREE-REV2-COMPOSITION-RAN",
        ) {
            return;
        }
        tree_composition_at_revision(2);
        println!("TREE-REV2-COMPOSITION-RAN");
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn explicit_tree_rev3_composition() {
        if !crate::ssim_form::run_at_revision(
            "3",
            "corruption_head::tests::explicit_tree_rev3_composition",
            "TREE-REV3-COMPOSITION-RAN",
        ) {
            return;
        }
        tree_composition_at_revision(3);
        println!("TREE-REV3-COMPOSITION-RAN");
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn explicit_tree_rev4_composition() {
        if !crate::ssim_form::run_at_revision(
            "4",
            "corruption_head::tests::explicit_tree_rev4_composition",
            "TREE-REV4-COMPOSITION-RAN",
        ) {
            return;
        }
        tree_composition_at_revision(4);
        // A masked slot absent from the base must be extracted for its tree.
        let src: Vec<_> = (0..96 * 96)
            .map(|i| [(i % 251) as u8, (i % 199) as u8, (i % 127) as u8])
            .collect();
        let dst: Vec<_> = src.iter().map(|p| p.map(|v| v / 2)).collect();
        let rs = crate::RgbSlice::new(&src, 96, 96);
        let ds = crate::RgbSlice::new(&dst, 96, 96);
        let base = base_at_revision(4);
        let mut b = Builder::single_stump(300, 0.25, -100.0, -100.0);
        b.caller_input_width = 1825;
        b.revision_field = 4;
        let head = CorruptionHead::from_bytes(&b.build_version(REVISION_INPUT_VERSION)).unwrap();
        let mut candidate = crate::BakeScorer::new(&base)
            .unwrap()
            .with_corruption_head(&head, None)
            .unwrap()
            .with_parallel(false);
        let actual = candidate.compute(&rs, &ds, None).unwrap();
        let req = crate::research::Request::for_slots(
            crate::feature_set_id::SlotSet::from_slots([13, 300]),
            1825,
        );
        let canonical = crate::research::extract(&req, &rs, &ds).unwrap();
        assert_ne!(canonical.values()[300], 0.0);
        assert_eq!(actual.features()[300], canonical.values()[300]);
        assert_eq!(
            actual.score(),
            candidate
                .score_features(canonical.values(), 96, 96, None)
                .unwrap()
        );
        println!("TREE-REV4-COMPOSITION-RAN");
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn explicit_tree_rev5_composition() {
        if !crate::ssim_form::run_at_revision(
            "5",
            "corruption_head::tests::explicit_tree_rev5_composition",
            "TREE-REV5-COMPOSITION-RAN",
        ) {
            return;
        }
        tree_composition_at_revision(5);
        println!("TREE-REV5-COMPOSITION-RAN");
    }

    #[cfg(all(feature = "custom-profiles", feature = "feature-regime-v2"))]
    fn tree_composition_at_revision(revision: u32) {
        let src: Vec<_> = (0..96 * 96)
            .map(|i| [(i % 251) as u8, (i % 199) as u8, (i % 127) as u8])
            .collect();
        // A global contrast change avoids the known near-identity Rev2
        // raw-moment assertion; this test checks composition, not that formula.
        let dst: Vec<_> = src.iter().map(|p| p.map(|v| v / 2)).collect();
        let rs = crate::RgbSlice::new(&src, 96, 96);
        let ds = crate::RgbSlice::new(&dst, 96, 96);
        let base = base_at_revision(revision);
        let mut plain = crate::BakeScorer::new(&base).unwrap().with_parallel(false);
        let expected = plain
            .prepare_steering(&rs, 8)
            .unwrap()
            .compute(&ds, None)
            .unwrap();
        for head_revision in [1, 2, 3, 4, 5] {
            for (value, active) in [(-100.0, false), (100.0, true)] {
                let mut b = Builder::single_stump(13, 0.25, value, value);
                b.caller_input_width = 372;
                b.revision_field = head_revision;
                let head =
                    CorruptionHead::from_bytes(&b.build_version(REVISION_INPUT_VERSION)).unwrap();
                let candidate = crate::BakeScorer::new(&base)
                    .unwrap()
                    .with_corruption_head(&head, None);
                if revision != head_revision {
                    assert!(candidate.is_err(), "mismatched revision admitted");
                    continue;
                }
                let mut candidate = candidate.unwrap().with_parallel(false);
                // A negative base score masks activation in min(P,C), but not in steering.
                assert_eq!(
                    candidate.compute(&rs, &ds, None).unwrap().score(),
                    expected.result().score()
                );
                let mut worker = candidate.prepare_steering(&rs, 8).unwrap();
                let malformed = crate::RgbSlice::new(&dst[..64], 8, 8);
                assert!(worker.compute(&malformed, None).is_err());
                for _ in 0..2 {
                    match worker.compute(&ds, None) {
                        Err(crate::ZensimError::CorruptionDetected) => assert!(active),
                        Ok(actual) => {
                            assert!(!active);
                            assert_eq!(actual.result().score(), expected.result().score());
                            for y in [0, 32, 64] {
                                for x in [0, 32, 64] {
                                    assert_eq!(
                                        actual.refinement_gain(x, y, 32, 32),
                                        expected.refinement_gain(x, y, 32, 32)
                                    );
                                }
                            }
                        }
                        Err(e) => panic!("unexpected prepared error: {e}"),
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(all(feature = "custom-profiles", not(feature = "feature-regime-v2")))]
    fn tree_revision_checked_without_feature_planner() {
        if !crate::ssim_form::run_at_revision(
            "1",
            "corruption_head::tests::tree_revision_checked_without_feature_planner",
            "TREE-NOPLAN-RAN",
        ) {
            return;
        }
        let base = base_at_revision(1);
        for revision in [1, 2, 3] {
            let mut b = Builder::single_stump(13, 0.25, -5.0, 5.0);
            b.caller_input_width = 372;
            b.revision_field = revision;
            let head =
                CorruptionHead::from_bytes(&b.build_version(REVISION_INPUT_VERSION)).unwrap();
            let candidate = crate::BakeScorer::new(&base)
                .unwrap()
                .with_corruption_head(&head, None);
            assert_eq!(candidate.is_ok(), revision == 1);
        }
        println!("TREE-NOPLAN-RAN");
    }

    #[test]
    fn f32_contract_rounds_before_scaler_and_preserves_legacy_behavior() {
        let mut b = Builder::single_stump(3, 0.25, -5.0, 5.0);
        b.mean[0] = 1.0;
        b.scale[0] = 2.0_f64.powi(-24);
        let legacy = CorruptionHead::from_bytes(&b.build()).unwrap();
        let head = CorruptionHead::from_bytes(&b.build_version(F32_INPUT_VERSION)).unwrap();
        let mut row = [0.0_f64; 8];
        row[3] = 1.0 + 2.0_f64.powi(-25);
        // This perturbation vanishes in f32 BEFORE subtraction. Rounding the
        // standardized 0.5 instead would retain the wrong branch and fire.
        assert_eq!(legacy.decision_function(&row).unwrap(), 5.0);
        assert_eq!(head.decision_function(&row).unwrap(), -5.0);
        assert!(legacy.probability_f64(&row).unwrap() > legacy.deadband());
        assert!(head.probability_f64(&row).unwrap() < head.deadband());
        for value in [
            1.0,
            row[3],
            1.0 + 2.0_f64.powi(-24),
            1.0 + 2.0_f64.powi(-23),
            -1.0,
            f64::NAN,
            f64::INFINITY,
        ] {
            row[3] = value;
            let stored = row.map(|x| x as f32);
            let widened = stored.map(f64::from);
            assert_eq!(
                head.decision_function(&row).unwrap(),
                legacy.decision_function(&widened).unwrap()
            );
            assert_eq!(
                head.probability_f64(&row).unwrap(),
                head.probability(&stored).unwrap()
            );
            assert_eq!(head.score_f64(&row).unwrap(), head.score(&stored).unwrap());
        }
    }

    #[test]
    fn input_precision_version_is_hash_bound_and_unknown_versions_refuse() {
        let b = Builder::single_stump(3, 0.5, -2.0, 7.0);
        let mut bytes = b.build();
        bytes[4..6].copy_from_slice(&F32_INPUT_VERSION.to_le_bytes());
        assert!(matches!(
            CorruptionHead::from_bytes(&bytes),
            Err(CorruptionHeadError::SchemaHashMismatch { .. })
        ));
        bytes[4..6].copy_from_slice(&5_u16.to_le_bytes());
        assert!(matches!(
            CorruptionHead::from_bytes(&bytes),
            Err(CorruptionHeadError::UnsupportedVersion { got: 5, .. })
        ));
    }

    #[test]
    fn round_trip_a_stump() {
        let b = Builder::single_stump(3, 0.5, -2.0, 7.0);
        let head = CorruptionHead::from_bytes(&b.build()).expect("parse");
        assert_eq!(head.caller_input_width(), 8);
        assert_eq!(head.declared_feature_ids(), &[3]);
        assert_eq!(head.n_trees(), 1);
        // f3 = 0.25 <= 0.5 -> left leaf -2.0; sigmoid(-2) = 0.11920292202211755
        let row = [0.0f64, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(head.decision_function(&row).unwrap(), -2.0);
        let p = head.probability_f64(&row).unwrap();
        assert!((p - 1.0 / (1.0 + 2.0f64.exp())).abs() < 1e-18, "{p}");
        // f3 = 0.75 > 0.5 -> right leaf 7.0
        let row2 = [0.0f64, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(head.decision_function(&row2).unwrap(), 7.0);
    }

    #[test]
    fn a_znpr_bake_is_refused_at_byte_zero() {
        let mut bytes = vec![0u8; 256];
        bytes[0..4].copy_from_slice(b"ZNPR");
        match CorruptionHead::from_bytes(&bytes) {
            Err(CorruptionHeadError::BadMagic { got }) => assert_eq!(&got, b"ZNPR"),
            other => panic!("expected BadMagic, got {other:?}"),
        }
    }

    #[test]
    fn a_flipped_shape_field_fails_the_schema_hash() {
        let b = Builder::single_stump(3, 0.5, -2.0, 7.0);
        let mut bytes = b.build();
        // Claim a wider caller layout without re-hashing: exactly the edit a
        // hand-patched file would make, and the one that would otherwise
        // gather the wrong slot.
        bytes[16..20].copy_from_slice(&16u32.to_le_bytes());
        assert!(matches!(
            CorruptionHead::from_bytes(&bytes),
            Err(CorruptionHeadError::SchemaHashMismatch { .. })
        ));
    }

    #[test]
    fn a_short_feature_row_is_refused_never_scored_as_a_prefix() {
        let head = CorruptionHead::from_bytes(&Builder::single_stump(3, 0.5, -2.0, 7.0).build())
            .expect("parse");
        let short = [0.0f64; 4];
        assert!(matches!(
            head.probability_f64(&short),
            Err(CorruptionHeadError::FeatureLenMismatch {
                expected: 8,
                got: 4
            })
        ));
    }

    #[test]
    fn a_cyclic_tree_is_refused_at_load() {
        let mut b = Builder::single_stump(3, 0.5, -2.0, 7.0);
        // Point the root's left child at itself.
        b.nodes[0].left = 0;
        let bytes = b.build();
        assert!(matches!(
            CorruptionHead::from_bytes(&bytes),
            Err(CorruptionHeadError::MalformedTree { .. })
        ));
    }

    #[test]
    fn a_declared_id_past_the_caller_width_is_refused() {
        let mut b = Builder::single_stump(3, 0.5, -2.0, 7.0);
        b.declared_ids = vec![9]; // width is 8
        let bytes = b.build();
        assert!(matches!(
            CorruptionHead::from_bytes(&bytes),
            Err(CorruptionHeadError::DeclaredIdOutOfRange { .. })
        ));
    }

    #[test]
    fn nan_is_routed_by_the_nodes_own_flag() {
        let mut b = Builder::single_stump(3, 0.5, -2.0, 7.0);
        b.nodes[0].flags = NODE_FLAG_MISSING_LEFT;
        let head = CorruptionHead::from_bytes(&b.build()).expect("parse");
        let mut row = [0.0f64; 8];
        row[3] = f64::NAN;
        assert_eq!(head.decision_function(&row).unwrap(), -2.0);

        let mut b2 = Builder::single_stump(3, 0.5, -2.0, 7.0);
        b2.nodes[0].flags = 0;
        let head2 = CorruptionHead::from_bytes(&b2.build()).expect("parse");
        assert_eq!(head2.decision_function(&row).unwrap(), 7.0);
    }

    #[test]
    fn the_clip_is_applied_before_the_split_test() {
        let mut b = Builder::single_stump(3, 7.5, -2.0, 7.0);
        b.clip = 4.0;
        let head = CorruptionHead::from_bytes(&b.build()).expect("parse");
        let mut row = [0.0f64; 8];
        // Raw 100 would be > 7.5 (right); clipped to 4.0 it is <= 7.5 (left).
        row[3] = 100.0;
        assert_eq!(head.decision_function(&row).unwrap(), -2.0);
    }

    /// The bracket rule is the one place a "reasonable" implementation
    /// silently disagrees with what sklearn actually runs, so it gets its own
    /// test. Every expected value below was read off `iso.predict` /
    /// `np.interp` on this exact fixture, not derived by hand.
    #[test]
    fn interp_matches_np_interps_rightmost_bracket() {
        let xs = [0.0, 0.25, 0.25, 0.75, 1.0];
        let ys = [0.0, 0.10, 0.60, 0.60, 1.0];
        // On a duplicated knot the RIGHTMOST bracket wins: (2, 3) -> 0.60.
        // scipy's `_call_linear` would say 0.10 here; `np.interp`, which is
        // what `interp1d(kind="linear")` dispatches to, says 0.60 — and 0.60
        // is what `scipy.interpolate.interp1d(...)(0.25)` returns.
        assert_eq!(interp_linear(0.25, &xs, &ys), 0.60);
        // Below/above the range clips to the endpoint values.
        assert_eq!(interp_linear(-5.0, &xs, &ys), 0.0);
        assert_eq!(interp_linear(5.0, &xs, &ys), 1.0);
        // Interior of the flat run stays on the plateau.
        assert_eq!(interp_linear(0.5, &xs, &ys), 0.60);
        assert_eq!(interp_linear(0.3, &xs, &ys), 0.60);
    }

    /// The property the rightmost bracket buys, stated on its own: a query
    /// exactly on a knot returns that knot's value with ZERO rounding, because
    /// the evaluation degenerates to `slope * 0 + ys[j]`. Isotonic fits are
    /// made of plateau edges, so this is the common case, not a corner.
    #[test]
    fn an_on_knot_query_returns_the_knot_value_exactly() {
        let xs = [0.0, 0.1, 0.37, 0.61, 0.9, 1.0];
        let ys = [0.02, 0.31, 0.315, 0.7, 0.7, 0.99];
        for (i, &x) in xs.iter().enumerate() {
            assert_eq!(
                interp_linear(x, &xs, &ys).to_bits(),
                ys[i].to_bits(),
                "knot {i}"
            );
        }
    }

    #[test]
    fn gate_score_takes_the_minimum_only_after_activation() {
        // Not flagged (head score above the deadband): passthrough.
        assert_eq!(gate_score(83.0, 55.0, 10.0), 83.0);
        // Flagged, positive dial: capped by the catcher's own score.
        assert_eq!(gate_score(83.0, 2.0, 10.0), 2.0);
        // Flagged, already-negative dial: left alone (min, not clamp).
        assert_eq!(gate_score(-40.0, 2.0, 10.0), -40.0);
        // A ZNPR catcher can supply a negative failure score too.
        assert_eq!(gate_score(-40.0, -60.0, 10.0), -60.0);
        // Exactly at the deadband is NOT flagged (strict `<`), matching the
        // Python rule's strict `p > T`.
        assert_eq!(gate_score(83.0, 10.0, 10.0), 83.0);
        assert_eq!(
            gate_score(83.0, 10.0_f64.next_down(), 10.0),
            10.0_f64.next_down()
        );
        assert_eq!(gate_score(83.0, 10.0_f64.next_up(), 10.0), 83.0);
    }

    #[test]
    fn active_verdict_does_not_require_lowering_an_already_bad_score() {
        let head = CorruptionHead::from_bytes(&Builder::single_stump(3, 0.5, -10.0, 10.0).build())
            .unwrap();
        let mut features = vec![0.0_f64; head.caller_input_width()];
        features[3] = 1.0;
        let verdict = head.verdict(&features, -40.0).unwrap();
        assert!(verdict.fired);
        assert!(verdict.head_score > -40.0);
        assert_eq!(verdict.gated_score, -40.0);
    }

    #[test]
    fn deadband_score_and_deadband_agree_on_the_boundary() {
        let head = CorruptionHead::from_bytes(&Builder::single_stump(3, 0.5, -2.0, 7.0).build())
            .expect("parse");
        assert_eq!(head.deadband(), 0.9);
        assert_eq!(head.deadband_score(), 100.0 * (1.0 - 0.9));
    }
}

/// G5 of `docs/PLAN_CORRHEAD_SERVING_2026-09-06.md`: attaching a head must
/// never widen the walk. Separate module because it needs the plan machinery,
/// which only exists under `feature-regime-v2`.
#[cfg(all(test, feature = "feature-regime-v2"))]
mod servability_tests {
    use super::tests::Builder;
    use super::*;
    use crate::profile::ZensimProfile;

    /// A head over `ids`, in `width`-wide caller space, whose one stump reads
    /// the first declared id. Enough structure to exercise the plan check —
    /// which cares about the DECLARATION, not about what the trees do with it.
    fn head_over(width: u32, ids: Vec<u16>) -> CorruptionHead {
        let n = ids.len();
        let mut b = Builder::single_stump(ids[0], 0.5, -1.0, 1.0);
        b.caller_input_width = width;
        b.declared_ids = ids;
        b.mean = vec![0.0; n];
        b.scale = vec![1.0; n];
        CorruptionHead::from_bytes(&b.build()).expect("parse")
    }

    /// The whole reason the theory lane chose `f0..f227`: that slice is FREE at
    /// D's `V1PoolsMode::Peaks` walk, so the head costs D nothing beyond its
    /// own forward pass.
    #[test]
    fn the_basic_plus_peaks_slice_is_servable_by_profile_d() {
        let head = head_over(372, (0u16..228).collect());
        head.check_servable_by(ZensimProfile::D)
            .expect("f0..f227 must be servable by D");
    }

    #[test]
    fn named_profile_refuses_another_head_revision() {
        if !crate::ssim_form::run_at_revision(
            "1",
            "corruption_head::servability_tests::named_profile_refuses_another_head_revision",
            "NAMED-TREE-REVISION-RAN",
        ) {
            return;
        }
        let mut head = head_over(372, (0..228).collect());
        head.check_servable_by(ZensimProfile::D).unwrap();
        for revision in [
            crate::feature_defs::FormulaRevision::Rev2,
            crate::feature_defs::FormulaRevision::Rev3,
        ] {
            head.formula_revision = revision;
            match head.check_servable_by(ZensimProfile::D) {
                Err(CorruptionHeadError::NotServable { detail, .. }) => {
                    assert!(detail.contains("another feature revision"))
                }
                other => panic!("unexpected admission: {other:?}"),
            }
        }
        println!("NAMED-TREE-REVISION-RAN");
    }

    /// The NEGATIVE CONTROL, and the one that makes the gate mean something: a
    /// head reaching into the masked/IW block would force `V1PoolsMode::Full`
    /// and silently make D as expensive as B. It is refused, and the refusal
    /// names the slots rather than saying "mismatch".
    #[test]
    fn a_head_reaching_into_the_masked_iw_block_is_refused_by_profile_d() {
        let head = head_over(372, vec![0, 1, 300]);
        match head.check_servable_by(ZensimProfile::D) {
            Err(CorruptionHeadError::NotServable { profile, detail }) => {
                assert_eq!(profile, ZensimProfile::D.name());
                assert!(
                    detail.contains("300"),
                    "the refusal must name the offending slot, got: {detail}"
                );
            }
            other => panic!("expected NotServable, got {other:?}"),
        }
    }

    /// The check is about the DECLARED ids, so the caller-space width the head
    /// was baked at cannot change the answer. Same read set at 944 as at 372.
    #[test]
    fn the_verdict_does_not_depend_on_the_baked_caller_width() {
        let narrow = head_over(372, (0u16..228).collect());
        let wide = head_over(944, (0u16..228).collect());
        assert_eq!(
            narrow.check_servable_by(ZensimProfile::D).is_ok(),
            wide.check_servable_by(ZensimProfile::D).is_ok()
        );
        assert!(wide.check_servable_by(ZensimProfile::D).is_ok());
    }
}

/// G7 of `docs/PLAN_CORRHEAD_SERVING_2026-09-06.md`: a `Zensim` with a head
/// attached ranks a structurally-corrupted image BELOW its honest anchor,
/// where the dial alone ranked it above.
#[cfg(all(test, feature = "feature-regime-v2", feature = "candidate-profiles"))]
mod wiring_tests {
    use super::tests::Builder;
    use super::wiring_fixtures as fx;
    use super::*;
    use crate::profile::ZensimProfile;

    const W: usize = 128;
    const H: usize = 128;

    fn score(z: &crate::Zensim, r: &[[u8; 3]], d: &[[u8; 3]]) -> crate::ZensimResult {
        z.compute(
            &crate::source::RgbSlice::new(r, W, H),
            &crate::source::RgbSlice::new(d, W, H),
        )
        .expect("compute")
    }

    /// An ORACLE head over one feature: a real ZCTH file, parsed by the real
    /// reader, whose single stump separates the two rows it is shown.
    ///
    /// It is a FIXTURE, and saying so matters: this test gates the WIRING —
    /// that attaching a head reaches `gate_score` and flips the ordering — not
    /// the trained model's skill. The trained model's skill is gated
    /// end-to-end on the real gate grid by
    /// `scripts/verify_corrhead_serving.sh` (G4), which reproduces the theory
    /// lane's 671-of-672 through this same evaluator.
    fn oracle_head(fires_on: &[f64], not_on: &[f64]) -> CorruptionHead {
        // The most separating declared line, chosen by measurement rather than
        // by assumption about which feature a broken top row moves.
        let (j, _) = (0..228)
            .map(|j| (j, (fires_on[j] - not_on[j]).abs()))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .expect("a most-separating line");
        let mid = 0.5 * (fires_on[j] + not_on[j]);
        // Leaf values are raw log-odds: +10 -> P = 0.99995 (fires at 0.9),
        // -10 -> P = 4.5e-5 (does not).
        let (lo, hi) = if fires_on[j] > not_on[j] {
            (-10.0, 10.0)
        } else {
            (10.0, -10.0)
        };
        let mut b = Builder::single_stump(u16::try_from(j).expect("id fits"), mid, lo, hi);
        b.caller_input_width = 372;
        CorruptionHead::from_bytes(&b.build()).expect("parse")
    }

    #[test]
    fn an_attached_head_flips_an_ordering_the_dial_gets_wrong() {
        let refimg = fx::reference(W, H);
        // The honest anchor is a plain 3x3 blur — a heavy but HONEST loss,
        // and (measured) a positive dial score. The oracle catcher's active
        // score is near zero, so it can sort this defect below this anchor.
        // This wiring fixture establishes neither a universal q20 score nor
        // a catastrophic label for every duplicated row.
        let honest = fx::honest_blur_quantize(&refimg, W, H, true, 1);
        // `edge_duplicate_top_row` — the record's WORST family for the linear
        // head (17.2 % recall) and, measured here, one D's dial calls nearly
        // perfect.
        let corrupt = fx::duplicate_top_row(&refimg, W, H);

        let plain = crate::Zensim::new(ZensimProfile::D);
        let r_honest = score(&plain, &refimg, &honest);
        let r_corrupt = score(&plain, &refimg, &corrupt);

        // The PREMISE, asserted rather than assumed: the dial alone gets this
        // backwards. If this ever stops being true the test must be re-thought,
        // not quietly relaxed — so it fails loudly here.
        assert!(
            r_corrupt.score() > r_honest.score(),
            "premise: D's dial should rank the corruption ABOVE the honest \
             anchor (that is why a head exists). corrupt {:.4}, honest {:.4}",
            r_corrupt.score(),
            r_honest.score()
        );
        assert!(
            r_honest.score() > 0.0,
            "the honest anchor must score above zero for this oracle head to \
             to sort below it; got {:.4}",
            r_honest.score()
        );

        let head = oracle_head(r_corrupt.features(), r_honest.features());
        // The dynamic candidate surface returns the FINAL gated score on
        // both cached rows and pixels. This fixture proves wiring, not skill.
        let model = crate::mlp::Model::from_bytes(include_bytes!(
            "../weights/d_sdr_add156_id100_negrich_dial_byid_2026-09-06.bin"
        ))
        .unwrap();
        let mut candidate = crate::BakeScorer::new(&model)
            .unwrap()
            .with_corruption_head(&head, None)
            .unwrap();
        for (pixels, expected) in [
            (
                &corrupt,
                r_corrupt
                    .score()
                    .min(head.score_f64(r_corrupt.features()).unwrap()),
            ),
            (&honest, r_honest.score()),
        ] {
            let result = candidate
                .compute(
                    &crate::RgbSlice::new(&refimg, W, H),
                    &crate::RgbSlice::new(pixels, W, H),
                    None,
                )
                .unwrap();
            assert_eq!(result.score().to_bits(), expected.to_bits());
            assert_eq!(
                candidate
                    .score_features(result.features(), W as u32, H as u32, None)
                    .unwrap()
                    .to_bits(),
                expected.to_bits()
            );
        }
        let z = crate::Zensim::new(ZensimProfile::D)
            .with_corruption_head(head)
            .expect("f0..f227 is servable by D");

        let v_corrupt = z
            .corruption_verdict(&r_corrupt)
            .expect("head attached")
            .expect("372-wide row");
        let v_honest = z
            .corruption_verdict(&r_honest)
            .expect("head attached")
            .expect("372-wide row");

        assert!(v_corrupt.fired, "the head must flag the corruption");
        assert!(!v_honest.fired, "the head must NOT flag the honest anchor");
        assert!(
            v_corrupt.gated_score < v_honest.gated_score,
            "with the head attached the corruption must rank BELOW the honest \
             anchor: gated corrupt {:.4} vs honest {:.4}",
            v_corrupt.gated_score,
            v_honest.gated_score
        );
        // And the ungated score is untouched — attaching a head changes no
        // score any existing caller can observe.
        assert_eq!(v_corrupt.perceptual_score, r_corrupt.score());
        assert_eq!(v_honest.gated_score, r_honest.score());
    }

    #[test]
    fn no_head_attached_means_no_verdict_never_a_silently_ungated_one() {
        let refimg = fx::reference(W, H);
        let honest = fx::honest_blur_quantize(&refimg, W, H, true, 1);
        let z = crate::Zensim::new(ZensimProfile::D);
        let r = score(&z, &refimg, &honest);
        assert!(z.corruption_verdict(&r).is_none());
        assert!(z.corruption_head().is_none());
    }

    /// D retains the peaks block a Rev1 head can read; A (Rev7) and B
    /// (RefMoments2) refuse legacy 372-wide Rev1 heads.
    #[test]
    fn default_a_and_b_do_not_reuse_a_legacy_head_contract() {
        for profile in [ZensimProfile::A, ZensimProfile::B] {
            let mut builder = Builder::single_stump(13, 0.5, -1.0, 1.0);
            builder.caller_input_width = 372;
            let head = CorruptionHead::from_bytes(&builder.build()).unwrap();
            let error = crate::Zensim::new(profile)
                .with_corruption_head(head)
                .unwrap_err();
            assert!(
                matches!(error, CorruptionHeadError::NotServable { detail, .. }
                if detail.contains("another feature revision"))
            );
        }
        let reference = fx::reference(W, H);
        let distorted = fx::honest_blur_quantize(&reference, W, H, true, 1);
        let scored_a = score(
            &crate::Zensim::new(ZensimProfile::A),
            &reference,
            &distorted,
        );
        assert_eq!(scored_a.features().len(), 720);
        assert!(scored_a.features()[156..372].iter().all(|v| *v == 0.0));
        let scored_b = score(
            &crate::Zensim::new(ZensimProfile::B),
            &reference,
            &distorted,
        );
        assert_eq!(scored_b.features().len(), 288);
    }

    #[test]
    fn profile_d_emits_372_and_keeps_the_peaks_block() {
        let refimg = fx::reference(W, H);
        let honest = fx::honest_blur_quantize(&refimg, W, H, true, 1);
        #[allow(clippy::single_element_loop)]
        for p in [ZensimProfile::D] {
            let z = crate::Zensim::new(p);
            let r = score(&z, &refimg, &honest);
            let f = r.features();
            assert_eq!(f.len(), 372, "{p:?} feature width");
            assert!(
                f[156..228].iter().any(|v| *v != 0.0),
                "{p:?} must populate the peaks block the head reads"
            );
        }
        // D zeroes the pool block above the head's slice — that is the
        // optimization, and it is why the head was scoped to f0..f227.
        let z = crate::Zensim::new(ZensimProfile::D);
        let f = score(&z, &refimg, &honest).features().to_vec();
        assert!(
            f[228..].iter().all(|v| *v == 0.0),
            "D should skip the masked/IW pools"
        );
    }
}

/// Deterministic image fixtures for the runtime wiring test and its probes.
/// Built in code so the test depends on no corpus and no `/mnt/v` path.
#[cfg(test)]
mod wiring_fixtures {
    /// A structured synthetic reference: a coloured gradient with a
    /// high-frequency checker and a couple of hard edges, so the metric has
    /// real structure to measure rather than a flat field.
    pub(super) fn reference(w: usize, h: usize) -> Vec<[u8; 3]> {
        let mut v = vec![[0u8; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let checker = if (x / 4 + y / 4) % 2 == 0 { 40u8 } else { 0 };
                let edge = if x > w / 3 && x < w / 2 && y > h / 4 {
                    70u8
                } else {
                    0
                };
                v[y * w + x] = [
                    ((x * 255 / w) as u8).saturating_add(checker),
                    ((y * 255 / h) as u8).saturating_add(edge),
                    (((x + y) * 255 / (w + h)) as u8).saturating_add(checker / 2),
                ];
            }
        }
        v
    }

    /// An HONEST heavy degradation: a 3x3 box blur plus coarse quantization —
    /// the shape a very-low-quality encode has. Nothing structural is broken.
    pub(super) fn honest_blur_quantize(
        src: &[[u8; 3]],
        w: usize,
        h: usize,
        blur: bool,
        qstep: u8,
    ) -> Vec<[u8; 3]> {
        let mut v = vec![[0u8; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0u32; 3];
                let mut n = 0u32;
                let r = i32::from(blur);
                for dy in -r..=r {
                    for dx in -r..=r {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                            let p = src[ny as usize * w + nx as usize];
                            for c in 0..3 {
                                acc[c] += u32::from(p[c]);
                            }
                            n += 1;
                        }
                    }
                }
                for c in 0..3 {
                    let m = (acc[c] / n) as u8;
                    v[y * w + x][c] = if qstep > 1 { (m / qstep) * qstep } else { m };
                }
            }
        }
        v
    }

    /// `edge_duplicate_top_row` — the record's worst family for the linear
    /// head (17.2 % recall).
    pub(super) fn duplicate_top_row(src: &[[u8; 3]], w: usize, h: usize) -> Vec<[u8; 3]> {
        let mut v = src.to_vec();
        if h >= 2 {
            for x in 0..w {
                v[w + x] = v[x];
            }
        }
        v
    }
}
