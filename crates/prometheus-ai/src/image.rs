//! Images in messages: telling an image file from its bytes, its size in pixels, base64, the
//! label it is shown and named by, and the data URLs the OpenAI APIs take.
//!
//! Every way an image enters a conversation goes through [`Picture::from_bytes`]: an `@`-named
//! file, a pasted path, the clipboard, the `read` tool, and imported sessions. So the same
//! checks, the same size limit and the same label apply everywhere.

use std::fmt::Write as _;

/// The most of one image sent, in bytes: about 5 MB once base64-encoded, the common limit.
pub const MAX_BYTES: usize = 3_750_000;

/// The media type of an image file, by its extension; `None` for other files.
#[must_use]
pub fn media_type(path: &std::path::Path) -> Option<&'static str> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(match extension.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        _ => return None,
    })
}

/// The media type of an image, by its first bytes; `None` when they are not a PNG, JPEG, GIF
/// or WebP image, whatever the file is called.
#[must_use]
pub fn sniff(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// The width and height of an image, in pixels, from its header.
#[must_use]
pub fn dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    match sniff(bytes)? {
        "image/png" => Some((be32(bytes, 16)?, be32(bytes, 20)?)),
        "image/gif" => Some((u32::from(le16(bytes, 6)?), u32::from(le16(bytes, 8)?))),
        "image/jpeg" => jpeg_dimensions(bytes),
        "image/webp" => webp_dimensions(bytes),
        _ => None,
    }
}

fn be32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn be16(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

fn le16(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

fn le24(bytes: &[u8], at: usize) -> Option<u32> {
    let three = bytes.get(at..at + 3)?;
    Some(u32::from(three[0]) | u32::from(three[1]) << 8 | u32::from(three[2]) << 16)
}

/// A JPEG's size, from its first start-of-frame segment.
fn jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut at = 2;
    loop {
        // Each segment starts with 0xFF, possibly padded with more of them.
        while *bytes.get(at)? == 0xff && *bytes.get(at + 1)? == 0xff {
            at += 1;
        }
        if *bytes.get(at)? != 0xff {
            return None;
        }
        let marker = *bytes.get(at + 1)?;
        match marker {
            // Markers that stand alone, without a length.
            0x01 | 0xd0..=0xd9 => at += 2,
            // A start of frame (not a table or arithmetic coding marker): precision, height,
            // width.
            0xc0..=0xcf if !matches!(marker, 0xc4 | 0xc8 | 0xcc) => {
                let height = be16(bytes, at + 5)?;
                let width = be16(bytes, at + 7)?;
                return Some((u32::from(width), u32::from(height)));
            }
            _ => at += 2 + usize::from(be16(bytes, at + 2)?),
        }
    }
}

/// A WebP's size, from its first chunk: lossy, lossless or extended.
fn webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    match bytes.get(12..16)? {
        b"VP8 " => Some((
            u32::from(le16(bytes, 26)? & 0x3fff),
            u32::from(le16(bytes, 28)? & 0x3fff),
        )),
        b"VP8L" => {
            let bits = u32::from_le_bytes(bytes.get(21..25)?.try_into().ok()?);
            Some(((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1))
        }
        b"VP8X" => Some((le24(bytes, 24)? + 1, le24(bytes, 27)? + 1)),
        _ => None,
    }
}

/// An image ready to send: its type, its bytes in base64, and what it is shown as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    /// `image/png`, `image/jpeg`, `image/gif` or `image/webp`.
    pub media_type: &'static str,
    /// The image, base64-encoded.
    pub data: String,
    /// Width and height in pixels, when the header says.
    pub size: Option<(u32, u32)>,
    /// The file's length in bytes.
    pub bytes: usize,
}

/// The longest side an image may have: Anthropic refuses more, and a refused image in the
/// history is sent again with every request after it.
pub const MAX_SIDE: u32 = 8_000;

impl Picture {
    /// The image in `bytes`, checked: it must be a PNG, JPEG, GIF or WebP image within
    /// [`MAX_BYTES`].
    ///
    /// # Errors
    ///
    /// Says why the bytes cannot be sent as an image.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let media_type =
            sniff(bytes).ok_or_else(|| "not a PNG, JPEG, GIF or WebP image".to_owned())?;
        if bytes.len() > MAX_BYTES {
            return Err(format!(
                "{}, over the {} limit for one image",
                file_size(bytes.len()),
                file_size(MAX_BYTES)
            ));
        }
        let size = dimensions(bytes);
        if let Some((width, height)) = size
            && (width > MAX_SIDE || height > MAX_SIDE)
        {
            return Err(format!(
                "{width}×{height} pixels, over the {MAX_SIDE} a side the providers accept; \
                 scale it down first"
            ));
        }
        Ok(Self {
            media_type,
            data: base64(bytes),
            size,
            bytes: bytes.len(),
        })
    }

    /// How it is named in labels, after the file's name: `1280×720 · 245 KB`.
    #[must_use]
    pub fn details(&self) -> String {
        let mut details = String::new();
        if let Some((width, height)) = self.size {
            let _ = write!(details, "{width}×{height} · ");
        }
        details.push_str(&file_size(self.bytes));
        details
    }

    /// The message block that carries it.
    #[must_use]
    pub fn block(&self) -> crate::ContentBlock {
        crate::ContentBlock::Image {
            media_type: self.media_type.to_owned(),
            data: self.data.clone(),
        }
    }
}

/// A file's length in words: `812 B`, `245 KB`, `3.1 MB`.
#[must_use]
pub fn file_size(bytes: usize) -> String {
    const KB: usize = 1024;
    const MB: usize = 1024 * 1024;
    if bytes < KB {
        format!("{bytes} B")
    } else if bytes < MB {
        format!("{} KB", (bytes + KB / 2) / KB)
    } else {
        // One decimal, in whole arithmetic.
        let tenths = (bytes * 10 + MB / 2) / MB;
        format!("{}.{} MB", tenths / 10, tenths % 10)
    }
}

/// What a model that takes no images gets in place of one.
#[must_use]
pub fn not_sent(model: &str) -> String {
    format!("(image not sent: {model} takes no images)")
}

/// `data:` URL of an image.
#[must_use]
pub fn data_url(media_type: &str, data: &str) -> String {
    format!("data:{media_type};base64,{data}")
}

/// The bytes of standard base64 `data`, padded or not, ignoring whitespace; `None` when it is
/// not base64.
#[must_use]
pub fn from_base64(data: &str) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(data.len() / 4 * 3);
    let mut buffer = 0_u32;
    let mut bits = 0_u32;
    for byte in data.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return None,
        };
        buffer = (buffer << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push(u8::try_from((buffer >> bits) & 0xff).ok()?);
        }
    }
    Some(bytes)
}

/// Standard base64, padded.
#[must_use]
pub fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let triple = chunk
            .iter()
            .enumerate()
            .fold(0_u32, |triple, (index, byte)| {
                triple | u32::from(*byte) << (16 - 8 * index)
            });
        for index in 0..4 {
            if index <= chunk.len() {
                let sextet = (triple >> (18 - 6 * index)) & 0x3f;
                encoded.push(char::from(ALPHABET[sextet as usize]));
            } else {
                encoded.push('=');
            }
        }
    }
    encoded
}

/// Test images: the smallest headers that carry a size.
#[cfg(test)]
pub(crate) mod samples {
    /// A PNG of `width`×`height`: signature and IHDR.
    pub fn png(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
        bytes.extend(width.to_be_bytes());
        bytes.extend(height.to_be_bytes());
        bytes.extend([8, 6, 0, 0, 0]);
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_the_standard() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64("héllo wörld".as_bytes()), "aMOpbGxvIHfDtnJsZA==");
        assert_eq!(
            from_base64("aMOpbGxvIHfDtnJsZA=="),
            Some("héllo wörld".as_bytes().to_vec())
        );
        assert_eq!(from_base64("Zg"), Some(b"f".to_vec()));
        assert_eq!(from_base64("not base64!"), None);
    }

    #[test]
    fn images_are_known_by_extension() {
        assert_eq!(
            media_type(std::path::Path::new("a/Shot.PNG")),
            Some("image/png")
        );
        assert_eq!(
            media_type(std::path::Path::new("photo.jpeg")),
            Some("image/jpeg")
        );
        assert_eq!(media_type(std::path::Path::new("notes.txt")), None);
        assert_eq!(data_url("image/png", "AAA="), "data:image/png;base64,AAA=");
    }

    #[test]
    fn each_format_tells_its_size() {
        assert_eq!(dimensions(&samples::png(1280, 720)), Some((1280, 720)));

        let mut gif = b"GIF89a".to_vec();
        gif.extend(640_u16.to_le_bytes());
        gif.extend(480_u16.to_le_bytes());
        assert_eq!(dimensions(&gif), Some((640, 480)));

        // SOI, an APP0 segment to skip, padding, then a baseline start of frame.
        let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe0, 0x00, 0x04, 0x00, 0x00, 0xff];
        jpeg.extend([0xff, 0xc0, 0x00, 0x11, 0x08]);
        jpeg.extend(600_u16.to_be_bytes());
        jpeg.extend(800_u16.to_be_bytes());
        assert_eq!(dimensions(&jpeg), Some((800, 600)));

        let riff = |chunk: &[u8], body: &[u8]| {
            let mut bytes = b"RIFF\0\0\0\0WEBP".to_vec();
            bytes.extend(chunk);
            bytes.extend(body);
            bytes
        };
        // After the chunk's size: a frame tag and a start code, then the size.
        let mut lossy = vec![0; 14];
        lossy[10..12].copy_from_slice(&300_u16.to_le_bytes());
        lossy[12..14].copy_from_slice(&200_u16.to_le_bytes());
        assert_eq!(dimensions(&riff(b"VP8 ", &lossy)), Some((300, 200)));
        let bits: u32 = (300 - 1) | ((200 - 1) << 14);
        let mut lossless = vec![0; 5];
        lossless.extend(bits.to_le_bytes());
        assert_eq!(dimensions(&riff(b"VP8L", &lossless)), Some((300, 200)));
        let mut extended = vec![0; 8];
        extended.extend(&(300_u32 - 1).to_le_bytes()[..3]);
        extended.extend(&(200_u32 - 1).to_le_bytes()[..3]);
        assert_eq!(dimensions(&riff(b"VP8X", &extended)), Some((300, 200)));

        assert_eq!(dimensions(b"plain text"), None);
    }

    #[test]
    fn a_picture_is_checked_and_labelled() {
        let picture = Picture::from_bytes(&samples::png(1280, 720)).expect("a picture");
        assert_eq!(picture.media_type, "image/png");
        assert_eq!(picture.details(), "1280×720 · 29 B");
        let refused = Picture::from_bytes(b"not an image").expect_err("not an image");
        assert!(refused.contains("not a PNG"), "{refused}");
        let mut huge = samples::png(1, 1);
        huge.resize(MAX_BYTES + 1, 0);
        let error = Picture::from_bytes(&huge).expect_err("too large");
        assert!(error.contains("over the 3.6 MB limit"), "{error}");
        assert_eq!(file_size(250_880), "245 KB");
        assert_eq!(file_size(3_250_000), "3.1 MB");
    }
}
