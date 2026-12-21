//! Making untrusted text safe to show on a terminal.
//!
//! A terminal obeys *control characters* hidden in the text it displays: the ESC byte
//! (0x1B) starts colour changes, cursor moves that overwrite earlier lines, title
//! changes and more. Model answers are untrusted, so before any of them reaches the
//! screen every control character except newline and tab is replaced by a readable
//! escape such as `\x1b`. Nothing is hidden or deleted: what the model sent stays visible.
//!
//! "Control character" is the Unicode category Cc (`char::is_control`): U+0000 to U+001F,
//! U+007F (DEL) and U+0080 to U+009F. The last group are the 8-bit "C1" codes; some
//! terminals treat U+009B as an escape introducer too. Carriage return (U+000D) is
//! escaped because it moves the cursor back and lets a line overwrite itself.
//!
//! This only changes what is *shown*. The audit log and the byte counts keep describing
//! the bytes the model really sent (counted when they arrive), so the evidence stays faithful.
//!
//! A second group (`is_display_hazard`) covers characters that are not control characters
//! but can reorder or hide text: bidi overrides such as U+202E, zero-width characters and
//! the invisible Unicode tag characters. This is targeted hardening, not protection against
//! look-alike (confusable) characters in general.
//!
//! Known limit: a model that writes the characters `\x1b` literally looks the same as an
//! escaped ESC. Escaping the backslash would change ordinary output (paths, LaTeX), so
//! it is not done.

/// `text` with every control character except newline and tab made visible.
pub fn sanitize(text: &str) -> String {
    let mut shown = String::with_capacity(text.len());
    for character in text.chars() {
        if needs_escape(character) {
            push_escape(&mut shown, character);
        } else {
            shown.push(character);
        }
    }
    shown
}

fn needs_escape(character: char) -> bool {
    if character.is_control() {
        return character != '\n' && character != '\t';
    }
    is_display_hazard(character)
}

/// Characters that are not control characters but can reorder, hide or disguise text on
/// screen. An explicit list: the standard library has no "format character" test, and
/// adding a dependency for one would not be worth it. Deliberately NOT listed: U+200D
/// (zero-width joiner), U+200C (zero-width non-joiner) and the emoji variation selectors
/// U+FE0E and U+FE0F, which real emoji and Persian or Indic text need and which cannot
/// reorder text. The tag characters (U+E0000 to U+E007F) are listed, so the flags of
/// England, Scotland and Wales (an emoji followed by tag characters) are shown as the
/// base emoji plus escapes: an accepted tradeoff.
fn is_display_hazard(character: char) -> bool {
    matches!(
        character,
        '\u{00AD}' // soft hyphen
            | '\u{061C}' // Arabic letter mark
            | '\u{180E}' // Mongolian vowel separator
            | '\u{200B}' // zero-width space
            | '\u{200E}' | '\u{200F}' // left-to-right and right-to-left marks
            | '\u{2028}' | '\u{2029}' // line and paragraph separators
            | '\u{202A}'..='\u{202E}' // bidi embeddings and overrides
            | '\u{2060}'..='\u{2064}' // word joiner, invisible operators
            | '\u{2066}'..='\u{2069}' // bidi isolates
            | '\u{206A}'..='\u{206F}' // deprecated format controls
            | '\u{FEFF}' // zero-width no-break space (byte order mark)
            | '\u{E0000}'..='\u{E007F}' // tag characters
    )
}

/// Appends `\x1b` for an ASCII control, `\u{9b}` for an 8-bit one.
fn push_escape(shown: &mut String, character: char) {
    use std::fmt::Write;
    let code = u32::from(character);
    // Writing into a `String` cannot fail, so the result is ignored.
    let _ = if code < 0x80 {
        write!(shown, "\\x{code:02x}")
    } else {
        write!(shown, "\\u{{{code:x}}}")
    };
}

/// Untrusted bytes (a file name, a path) shown as one quoted, single-line field that can be
/// read back exactly (Task 9, Slice 3A).
///
/// - **Backslash and quote** become `\\` and `\"`, newline and tab `\n` and `\t`.
/// - **Every other control or display-hazard character** goes through `sanitize`: `\x1b` for an
///   ASCII control (below 0x80), `\u{9b}` or `\u{202e}` for the others.
/// - **Bytes that are not valid UTF-8** become `\xNN`, always with NN of 80 or more.
///
/// Because a real backslash is doubled first, every single backslash in the result starts an
/// escape that Assay added. A `\xNN` below 80 is an ASCII control character; one of 80 or
/// above is a byte that was not UTF-8. So the original bytes can be recovered. This changes
/// only what is shown. It does not make a name harmless to a reader who acts on its words.
pub fn quote_bytes(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut escaped = String::with_capacity(bytes.len() + 2);
    for chunk in bytes.utf8_chunks() {
        for character in chunk.valid().chars() {
            match character {
                '\\' => escaped.push_str("\\\\"),
                '"' => escaped.push_str("\\\""),
                '\n' => escaped.push_str("\\n"),
                '\t' => escaped.push_str("\\t"),
                other => escaped.push(other),
            }
        }
        for byte in chunk.invalid() {
            // Writing into a `String` cannot fail, so the result is ignored.
            let _ = write!(escaped, "\\x{byte:02x}");
        }
    }
    format!("\"{}\"", sanitize(&escaped))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoted_bytes_are_one_line_and_can_be_read_back() {
        assert_eq!(quote_bytes(b"plain.txt"), "\"plain.txt\"");
        assert_eq!(quote_bytes(b"a\\b\"c"), "\"a\\\\b\\\"c\"");
        assert_eq!(quote_bytes(b"two\nlines\ttab"), "\"two\\nlines\\ttab\"");
        assert_eq!(quote_bytes(b"esc\x1b[2J"), "\"esc\\x1b[2J\"");
        assert_eq!(
            quote_bytes("rtl\u{202e}txt.exe".as_bytes()),
            "\"rtl\\u{202e}txt.exe\""
        );
        assert_eq!(quote_bytes("c1\u{9b}".as_bytes()), "\"c1\\u{9b}\"");
        // Not UTF-8: each bad byte is shown, 80 or more, never confused with a control.
        assert_eq!(quote_bytes(b"bad\xff\x80end"), "\"bad\\xff\\x80end\"");
        // A name that spells an escape itself cannot pass for one Assay added.
        assert_eq!(quote_bytes(b"\\x1b"), "\"\\\\x1b\"");
        for sample in [
            &b"line\nbreak"[..],
            b"\r\x07\x1b\x7f",
            "\u{2028}\u{feff}\u{e0041}".as_bytes(),
            b"\xc3\x28",
        ] {
            let shown = quote_bytes(sample);
            assert!(
                !shown.contains('\n') && !shown.chars().any(char::is_control),
                "{shown}"
            );
        }
    }

    #[test]
    fn quoted_bytes_grow_at_most_four_times_plus_the_quotes() {
        // The worst cases per input byte: an ASCII control (4), a byte that is not UTF-8 (4),
        // a two-byte C1 control (6 for 2), a three-byte hazard (8 for 3), a tag (9 for 4).
        for (sample, count) in [
            (vec![0x1b_u8], 255),
            (vec![0xff_u8], 255),
            ("\u{9b}".as_bytes().to_vec(), 127),
            ("\u{202e}".as_bytes().to_vec(), 85),
            ("\u{e0041}".as_bytes().to_vec(), 63),
            (b"\\".to_vec(), 255),
        ] {
            let bytes = sample.repeat(count);
            assert!(quote_bytes(&bytes).len() <= 4 * bytes.len() + 2);
        }
    }

    #[test]
    fn plain_text_newline_tab_and_unicode_are_unchanged() {
        let text = "Hello, wörld! 日本語 🙂\n\tindented\n";
        assert_eq!(sanitize(text), text);
    }

    #[test]
    fn escape_cr_nul_and_del_are_made_visible() {
        assert_eq!(sanitize("a\x1b[31mred\x1b[0m"), "a\\x1b[31mred\\x1b[0m");
        assert_eq!(sanitize("one\rtwo"), "one\\x0dtwo");
        assert_eq!(sanitize("x\0y"), "x\\x00y");
        assert_eq!(sanitize("x\x7fy"), "x\\x7fy");
    }

    #[test]
    fn every_eight_bit_control_is_made_visible() {
        for code in 0x80_u32..=0x9f {
            let character = char::from_u32(code).unwrap();
            let shown = sanitize(&format!("a{character}b"));
            assert_eq!(shown, format!("a\\u{{{code:x}}}b"));
            assert!(!shown.chars().any(char::is_control));
        }
        // U+00A0 (no-break space) is the first character after the C1 range: not a control.
        assert_eq!(sanitize("\u{a0}"), "\u{a0}");
    }

    #[test]
    fn nothing_that_survives_can_be_a_control_character() {
        let everything: String = (0_u32..0x300).filter_map(char::from_u32).collect();
        let shown = sanitize(&everything);
        assert!(
            shown
                .chars()
                .all(|c| !c.is_control() || c == '\n' || c == '\t')
        );
    }

    #[test]
    fn a_sequence_split_across_pieces_is_still_escaped() {
        // Each piece is sanitized on its own; the dangerous ESC is escaped wherever it falls.
        let first = sanitize("start \x1b");
        let second = sanitize("[31mred");
        assert_eq!(format!("{first}{second}"), "start \\x1b[31mred");
    }

    fn hazards() -> Vec<char> {
        let ranges: [(u32, u32); 12] = [
            (0x00AD, 0x00AD),
            (0x061C, 0x061C),
            (0x180E, 0x180E),
            (0x200B, 0x200B),
            (0x200E, 0x200F),
            (0x2028, 0x2029),
            (0x202A, 0x202E),
            (0x2060, 0x2064),
            (0x2066, 0x2069),
            (0x206A, 0x206F),
            (0xFEFF, 0xFEFF),
            (0xE0000, 0xE007F),
        ];
        ranges
            .iter()
            .flat_map(|(from, to)| *from..=*to)
            .filter_map(char::from_u32)
            .collect()
    }

    #[test]
    fn bidi_zero_width_and_tag_characters_are_made_visible() {
        for character in hazards() {
            let code = u32::from(character);
            let shown = sanitize(&format!("a{character}b"));
            assert_eq!(shown, format!("a\\u{{{code:x}}}b"), "U+{code:04X}");
        }
        assert_eq!(sanitize("gnp\u{202e}exe.png"), "gnp\\u{202e}exe.png");
    }

    #[test]
    fn the_characters_just_outside_each_range_are_unchanged() {
        // One below and one above each range edge (skipping neighbours that are themselves listed).
        for code in [
            0x00AC,
            0x00AE,
            0x061B,
            0x061D,
            0x180D,
            0x180F,
            0x200A,
            0x2010,
            0x2027,
            0x202F,
            0x205F,
            0x2065,
            0x2070,
            0xFEFE,
            0xFF00,
            0xDFFFF_u32,
            0xE0080,
        ] {
            let Some(character) = char::from_u32(code) else {
                continue;
            };
            let text = character.to_string();
            assert_eq!(sanitize(&text), text, "U+{code:04X}");
        }
    }

    #[test]
    fn joiners_variation_selectors_and_ordinary_rtl_text_are_unchanged() {
        // ZWJ family emoji, ZWNJ in Persian, emoji presentation selector, Arabic and Hebrew letters.
        for text in [
            "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}",
            "\u{645}\u{6CC}\u{200C}\u{62E}\u{648}\u{627}\u{647}\u{645}",
            "\u{2764}\u{FE0F}",
            "\u{2764}\u{FE0E}", // text presentation selector (FE0E)
            "\u{645}\u{631}\u{62D}\u{628}\u{627} \u{5E9}\u{5DC}\u{5D5}\u{5DD}",
        ] {
            assert_eq!(sanitize(text), text);
        }
    }

    #[test]
    fn a_subdivision_flag_emoji_shows_its_tag_characters_as_text() {
        // Flag of England: black flag, tags g b e n g, cancel tag. Accepted tradeoff
        // (see `is_display_hazard`): the tags are visible instead of drawing one flag.
        let england = "\u{1F3F4}\u{E0067}\u{E0062}\u{E0065}\u{E006E}\u{E0067}\u{E007F}";
        assert_eq!(
            sanitize(england),
            "\u{1F3F4}\\u{e0067}\\u{e0062}\\u{e0065}\\u{e006e}\\u{e0067}\\u{e007f}"
        );
    }
}
