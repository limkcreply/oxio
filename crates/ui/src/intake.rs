//! Files the user hands over with a message: dropped into the terminal, or attached in the
//! VS Code panel. Images travel as markers the kernel turns into image content. Documents
//! and text files are read here and placed in front of the message.

use std::path::Path;

use crate::{IMAGE_MARKER_CLOSE, IMAGE_MARKER_OPEN};

/// Image extensions oxio recognizes when a file is dropped/pasted into the
/// composer. Matches the wire adapters' supported media types.
pub(crate) const IMAGE_EXTS: [&str; 5] = ["png", "jpg", "jpeg", "gif", "webp"];

/// Below this, a shared file's full content is inlined directly (convenient one-shot).
/// Above it, we present a MANIFEST instead and let the AI read what it needs - you can't
/// dump a 100MB workbook/pdf into the turn and hope the model digests it.
pub(crate) const INTAKE_MAX_BYTES: usize = 32 * 1024;

/// Files per message. Providers cap images per request, and every file costs context.
pub(crate) const MAX_FILES: usize = 10;

/// Text inlined across all of one message's files. Past it, files go as a manifest.
const INLINE_BUDGET: usize = 128 * 1024;

fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .is_some_and(|e| IMAGE_EXTS.contains(&e.as_str()))
}

/// Build the turn text for a proactively-read file. Small file → inline the whole thing.
/// Large file → a MANIFEST: its structure (spreadsheet sheet list, or line/size counts),
/// a short head preview, and how to read specific parts with `read_file`. The AI then
/// chooses what to pull, instead of drowning in (or truncating) a huge dump.
pub(crate) fn inject_file(path: &str, content: &str, user_msg: &str) -> String {
    format!(
        "{}\n\n---\n\nUser message: {user_msg}",
        file_block(path, content, INTAKE_MAX_BYTES)
    )
}

/// `room` is how much of the inline budget is left. A file that doesn't fit gets a manifest.
fn file_block(path: &str, content: &str, room: usize) -> String {
    if content.len() <= INTAKE_MAX_BYTES.min(room) {
        return format!("The user shared the file {path}. Its contents:\n\n{content}");
    }
    let lines = content.lines().count();
    let kb = content.len() / 1024;
    // Spreadsheet structure lines (`# Workbook:` / `# Sheet: X (N rows)`) if present.
    let structure: Vec<&str> = content
        .lines()
        .filter(|l| l.starts_with("# Workbook:") || l.starts_with("# Sheet:"))
        .collect();
    let structure_block = if structure.is_empty() {
        String::new()
    } else {
        format!("Structure:\n{}\n\n", structure.join("\n"))
    };
    let head: String = content.lines().take(30).collect::<Vec<_>>().join("\n");
    format!(
        "The user shared {path} - it is large ({lines} lines, ~{kb} KB), so it is NOT inlined \
in full.\n\n{structure_block}First 30 lines:\n\n{head}\n\n[Read specific parts with read_file \
on {path}: use `offset`/`limit` for a line range, or `sheet=\"<name>\"` for one spreadsheet \
sheet.]"
    )
}

pub(crate) const READABLE: &str =
    "oxio reads images (png, jpg, gif, webp), PDF, Word, spreadsheets and text files";

pub(crate) enum Kind {
    Image,
    Document(tools::docs::DocKind),
    Text,
}

fn looks_like_image(head: &[u8]) -> bool {
    head.starts_with(b"\x89PNG\r\n\x1a\n")
        || head.starts_with(&[0xFF, 0xD8, 0xFF])
        || head.starts_with(b"GIF8")
        || (head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"WEBP")
}

fn looks_like_text(head: &[u8]) -> bool {
    if head.contains(&0) {
        return false;
    }
    match std::str::from_utf8(head) {
        Ok(_) => true,
        // The sample can end in the middle of a multi-byte character.
        Err(e) => e.error_len().is_none(),
    }
}

/// Whether oxio can hand this file to the model, decided by an allow-list: a real image, a
/// document the extractor knows, or text. Everything else is refused with a reason.
pub(crate) fn check(path: &Path) -> Result<Kind, String> {
    use std::io::Read;
    let name = path.display();
    if !path.is_file() {
        return Err(format!("{name} is not a file"));
    }
    let mut head = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(8192).read_to_end(&mut head))
        .map_err(|e| format!("{name} could not be read: {e}"))?;
    if head.is_empty() {
        return Err(format!("{name} is empty"));
    }
    if is_image(path) {
        return if looks_like_image(&head) {
            Ok(Kind::Image)
        } else {
            Err(format!("{name} is named as an image but isn't one"))
        };
    }
    if let Some(kind) = tools::docs::DocKind::from_path(path) {
        return Ok(Kind::Document(kind));
    }
    if looks_like_text(&head) {
        Ok(Kind::Text)
    } else {
        Err(format!("{name} can't be attached: {READABLE}"))
    }
}

fn read_document(path: &Path, kind: tools::docs::DocKind) -> Result<String, String> {
    let name = path.display();
    match tools::docs::extract(path, kind) {
        Ok(ex) if ex.scanned_pdf => Err(format!(
            "{name} is a scanned PDF (no text layer) - needs a vision model"
        )),
        Ok(ex) => Ok(ex.text),
        Err(e) => Err(format!("{name} could not be read: {e}")),
    }
}

/// The turn text for a message with any number of attached files, and one line per file
/// for the user saying what happened to it.
pub(crate) fn attach(paths: &[String], user_msg: &str) -> (String, Vec<String>) {
    let mut blocks = Vec::new();
    let mut images = String::new();
    let mut report = Vec::new();
    let mut room = INLINE_BUDGET;
    if paths.len() > MAX_FILES {
        report.push(format!(
            "only the first {MAX_FILES} of {} files were attached",
            paths.len()
        ));
    }
    for p in paths.iter().take(MAX_FILES) {
        let path = Path::new(p);
        let read = match check(path) {
            Err(why) => Err(why),
            Ok(Kind::Image) => {
                images.push_str(&format!("\n{IMAGE_MARKER_OPEN}{p}{IMAGE_MARKER_CLOSE}"));
                report.push(format!("attached image {p}"));
                continue;
            }
            Ok(Kind::Document(kind)) => read_document(path, kind),
            Ok(Kind::Text) => {
                std::fs::read_to_string(path).map_err(|_| format!("{p} isn't UTF-8 text"))
            }
        };
        match read {
            Ok(text) => {
                let block = file_block(p, &text, room);
                room = room.saturating_sub(block.len());
                blocks.push(block);
                report.push(format!("read {p}"));
            }
            Err(why) => report.push(why),
        }
    }
    // Without this, a message about "the attached file" sends the model looking for one.
    let refused: Vec<&String> = report
        .iter()
        .filter(|r| !r.starts_with("read ") && !r.starts_with("attached image "))
        .collect();
    if !refused.is_empty() {
        let list: Vec<&str> = refused.iter().map(|r| r.as_str()).collect();
        blocks.push(format!(
            "The user tried to attach more files, but they are NOT included:\n{}",
            list.join("\n")
        ));
    }
    let mut text = if blocks.is_empty() {
        user_msg.to_string()
    } else {
        format!("{}\n\n---\n\nUser message: {user_msg}", blocks.join("\n\n"))
    };
    text.push_str(&images);
    (text, report)
}

/// The first bytes of an mp3: an ID3 tag, then the MPEG audio frame marker 0xFF 0xFB.
#[cfg(test)]
pub(crate) const MP3_HEAD: &[u8] = b"ID3\x04\0\0\0\0\0\x0f\xff\xfb";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_file_reads_exactly_as_the_terminal_always_built_it() {
        assert_eq!(
            inject_file("a.txt", "hello", "what is this?"),
            "The user shared the file a.txt. Its contents:\n\nhello\n\n---\n\nUser message: what is this?"
        );
    }

    #[test]
    fn several_files_and_an_image_go_in_front_of_the_message() {
        let dir = std::env::temp_dir().join(format!("oxio-intake-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.md");
        let b = dir.join("b.rs");
        let img = dir.join("shot.png");
        std::fs::write(&a, "# notes").unwrap();
        std::fs::write(&b, "fn main() {}").unwrap();
        std::fs::write(&img, b"\x89PNG\r\n\x1a\nrest").unwrap();
        let paths: Vec<String> = [&a, &b, &img]
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let missing = dir.join("gone.txt").to_string_lossy().into_owned();
        let mut all = paths.clone();
        all.push(missing.clone());

        let (text, report) = attach(&all, "compare these");
        assert!(text.contains("# notes") && text.contains("fn main() {}"));
        assert!(text.contains("---\n\nUser message: compare these"));
        assert!(text.ends_with(&format!(
            "{IMAGE_MARKER_OPEN}{}{IMAGE_MARKER_CLOSE}",
            paths[2]
        )));
        assert_eq!(report.len(), 4);
        assert!(report[3].contains("is not a file"));

        let (plain, _) = attach(&[], "just text");
        assert_eq!(plain, "just text");
        assert!(text.contains("NOT included") && text.contains("gone.txt is not a file"));

        let mp3 = dir.join("song.mp3");
        std::fs::write(&mp3, MP3_HEAD).unwrap();
        let (only_refused, _) = attach(&[mp3.to_string_lossy().into_owned()], "what is this?");
        assert!(only_refused.contains("song.mp3 can't be attached"));
        assert!(only_refused.ends_with("User message: what is this?"));
    }

    #[test]
    fn only_images_documents_and_text_are_accepted() {
        let dir = std::env::temp_dir().join(format!("oxio-check-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            p
        };
        let ok = |p: &Path| check(p).is_ok();

        assert!(ok(&file("a.png", b"\x89PNG\r\n\x1a\n....")));
        assert!(ok(&file("a.webp", b"RIFF\0\0\0\0WEBPVP8 ")));
        assert!(ok(&file("Makefile", b"all:\n\tcargo build\n")));
        assert!(ok(&file("notes.weird", "caf\u{e9} \u{1F600}".as_bytes())));
        assert!(ok(&file("cut.txt", &"\u{e9}".as_bytes()[..1])));
        assert!(ok(&file("page.html", b"<!doctype html><p>hi</p>")));
        assert!(ok(&file("main.c", b"int main(void) { return 0; }")));
        assert!(ok(&file("lib.rs", b"pub fn f() {}")));

        let refused = [
            file("song.mp3", MP3_HEAD),
            file("clip.mp4", b"\0\0\0\x18ftypmp42"),
            file("a.zip", b"PK\x03\x04\x14\0\0\0"),
            file("fake.png", b"not a picture"),
            file("empty.txt", b""),
            file("nul.txt", b"text\0more"),
        ];
        for p in &refused {
            assert!(!ok(p), "{} should be refused", p.display());
        }
        let why = check(&refused[0]).err().unwrap();
        assert!(why.contains("song.mp3") && why.contains(READABLE));
        assert!(!ok(&dir));
    }

    #[test]
    fn eleven_files_keep_ten_and_big_text_stops_inlining() {
        let dir = std::env::temp_dir().join(format!("oxio-limit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let chunk = "a line of text\n".repeat(2000);
        let paths: Vec<String> = (0..11)
            .map(|i| {
                let p = dir.join(format!("f{i}.txt"));
                std::fs::write(&p, &chunk).unwrap();
                p.to_string_lossy().into_owned()
            })
            .collect();
        let (text, report) = attach(&paths, "go");
        assert!(report[0].contains("first 10 of 11"));
        assert_eq!(report.len(), 11);
        assert!(!text.contains("f10.txt"));
        let inlined = text.matches("Its contents:").count();
        let manifests = text.matches("NOT inlined").count();
        assert_eq!(inlined + manifests, 10);
        assert!(inlined >= 1 && manifests >= 1);
    }
}
