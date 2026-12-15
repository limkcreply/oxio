//! Recognises shell commands that only read the local machine, so `bash` can run them
//! without an approval prompt. Anything not recognised is treated as a write and asks.
//! Network commands (`curl`, `gh`, `wget`) are deliberately absent: they send data off the
//! machine. So are commands that can run other programs (`xargs`, `sed`, `awk`, `env`).

enum Tok {
    Word(String),
    /// `true` for `|`, `&&`, `||`, which need a command on both sides.
    Sep(bool),
}

fn tokenize(cmd: &str) -> Option<Vec<Tok>> {
    let mut toks = Vec::new();
    let mut word = String::new();
    let mut in_word = false;
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0;
    let flush = |toks: &mut Vec<Tok>, word: &mut String, in_word: &mut bool| {
        if *in_word {
            toks.push(Tok::Word(std::mem::take(word)));
            *in_word = false;
        }
    };
    while i < chars.len() {
        let c = chars[i];
        match c {
            ' ' | '\t' => flush(&mut toks, &mut word, &mut in_word),
            '\'' => {
                let end = chars[i + 1..].iter().position(|&x| x == '\'')? + i + 1;
                word.extend(&chars[i + 1..end]);
                in_word = true;
                i = end;
            }
            '"' => {
                let mut j = i + 1;
                loop {
                    let d = *chars.get(j)?;
                    match d {
                        '"' => break,
                        '\\' => {
                            word.push(*chars.get(j + 1)?);
                            j += 1;
                        }
                        '`' => return None,
                        '$' if chars.get(j + 1) == Some(&'(') => return None,
                        _ => word.push(d),
                    }
                    j += 1;
                }
                in_word = true;
                i = j;
            }
            '\\' => {
                word.push(*chars.get(i + 1)?);
                in_word = true;
                i += 1;
            }
            '`' | '(' | ')' => return None,
            '$' if chars.get(i + 1) == Some(&'(') => return None,
            ';' | '\n' => {
                flush(&mut toks, &mut word, &mut in_word);
                toks.push(Tok::Sep(false));
            }
            '|' => {
                flush(&mut toks, &mut word, &mut in_word);
                if chars.get(i + 1) == Some(&'|') {
                    i += 1;
                }
                toks.push(Tok::Sep(true));
            }
            '&' if chars.get(i + 1) == Some(&'&') => {
                flush(&mut toks, &mut word, &mut in_word);
                toks.push(Tok::Sep(true));
                i += 1;
            }
            '&' if chars.get(i + 1) == Some(&'>') => {
                // `&>/dev/null`
                let (target, next) = redirect_target(&chars, i + 2)?;
                if target != "/dev/null" {
                    return None;
                }
                flush(&mut toks, &mut word, &mut in_word);
                i = next;
                continue;
            }
            '&' => return None,
            '>' => {
                // Only output thrown away is allowed: `>/dev/null`, `2>/dev/null`, `2>&1`.
                let fd = if in_word && (word == "1" || word == "2") {
                    word.clear();
                    in_word = false;
                    true
                } else {
                    !in_word
                };
                if !fd {
                    return None;
                }
                flush(&mut toks, &mut word, &mut in_word);
                let mut j = i + 1;
                if chars.get(j) == Some(&'>') {
                    j += 1;
                }
                if chars.get(j) == Some(&'&') {
                    let d = chars.get(j + 1)?;
                    if *d != '1' && *d != '2' {
                        return None;
                    }
                    i = j + 2;
                    continue;
                }
                let (target, next) = redirect_target(&chars, j)?;
                if target != "/dev/null" {
                    return None;
                }
                i = next;
                continue;
            }
            '<' => {
                if matches!(chars.get(i + 1), Some('<') | Some('(')) {
                    return None;
                }
                flush(&mut toks, &mut word, &mut in_word);
                let (_, next) = redirect_target(&chars, i + 1)?;
                i = next;
                continue;
            }
            _ => {
                word.push(c);
                in_word = true;
            }
        }
        i += 1;
    }
    flush(&mut toks, &mut word, &mut in_word);
    Some(toks)
}

fn redirect_target(chars: &[char], mut i: usize) -> Option<(String, usize)> {
    while chars.get(i) == Some(&' ') {
        i += 1;
    }
    let start = i;
    while i < chars.len() && !matches!(chars[i], ' ' | ';' | '|' | '&' | '\n') {
        i += 1;
    }
    (i > start).then(|| (chars[start..i].iter().collect(), i))
}

const PLAIN: &[&str] = &[
    "ls", "cat", "head", "tail", "wc", "grep", "egrep", "fgrep", "pwd", "echo", "which", "type",
    "file", "stat", "du", "df", "tree", "cut", "tr", "nl", "diff", "cmp", "comm", "basename",
    "dirname", "realpath", "readlink", "whoami", "id", "uname", "column", "jq", "true", "false",
    "printf",
];

fn segment_is_read_only(words: &[String]) -> bool {
    let Some(first) = words.first() else {
        return false;
    };
    let cmd = first.rsplit('/').next().unwrap_or(first);
    let args = &words[1..];
    let has = |bad: &[&str]| {
        args.iter().any(|a| {
            bad.iter()
                .any(|b| a == b || a.starts_with(&format!("{b}=")))
        })
    };
    match cmd {
        _ if PLAIN.contains(&cmd) => true,
        "cd" => args.len() <= 1,
        "rg" => !has(&["--pre", "--pre-glob"]),
        "sort" => !args.iter().any(|a| a == "-o" || a.starts_with("--output")),
        "uniq" => args.iter().filter(|a| !a.starts_with('-')).count() <= 1,
        "date" => args.iter().all(|a| a.starts_with('+')),
        "find" => !has(&[
            "-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf",
            "-fls",
        ]),
        "git" => git_is_read_only(args),
        _ => false,
    }
}

fn git_is_read_only(args: &[String]) -> bool {
    let mut i = 0;
    while let Some(a) = args.get(i) {
        match a.as_str() {
            "-C" => i += 2,
            "--no-pager" => i += 1,
            _ => break,
        }
    }
    let Some(sub) = args.get(i) else {
        return false;
    };
    let rest = &args[i + 1..];
    if rest.iter().any(|a| a.starts_with("--output")) {
        return false;
    }
    let only_flags = |allowed: &[&str]| rest.iter().all(|a| allowed.contains(&a.as_str()));
    match sub.as_str() {
        "status" | "log" | "diff" | "show" | "blame" | "rev-parse" | "ls-files" | "ls-tree"
        | "describe" | "shortlog" | "cat-file" | "grep" | "rev-list" | "merge-base" => true,
        "branch" => only_flags(&[
            "-a",
            "-r",
            "-v",
            "-vv",
            "--list",
            "--all",
            "--remotes",
            "--show-current",
        ]),
        "tag" => only_flags(&["-l", "--list", "-n"]),
        "remote" => only_flags(&["-v"]),
        "stash" => matches!(
            rest.first().map(String::as_str),
            Some("list") | Some("show")
        ),
        "reflog" => rest.is_empty() || rest[0] == "show",
        "config" => matches!(
            rest.first().map(String::as_str),
            Some("--list" | "-l" | "--get" | "--get-all" | "--get-regexp")
        ),
        _ => false,
    }
}

/// True only when every command in `cmd` (split on `|`, `&&`, `||`, `;`, newlines) is a
/// recognised local read. Redirections other than discarding output make it false.
pub fn is_read_only(cmd: &str) -> bool {
    let Some(toks) = tokenize(cmd) else {
        return false;
    };
    let mut segment: Vec<String> = Vec::new();
    let mut any = false;
    let mut needs_next = false;
    for t in toks.into_iter().chain(std::iter::once(Tok::Sep(false))) {
        match t {
            Tok::Word(w) => segment.push(w),
            Tok::Sep(joins) => {
                if segment.is_empty() {
                    if joins || needs_next {
                        return false;
                    }
                    continue;
                }
                if !segment_is_read_only(&segment) {
                    return false;
                }
                any = true;
                needs_next = joins;
                segment.clear();
            }
        }
    }
    any && !needs_next
}

#[cfg(test)]
mod tests {
    use super::is_read_only;

    #[test]
    fn local_reads_and_chains_of_them_run_without_asking() {
        for c in [
            "ls -la",
            "cat src/main.rs",
            "rg -n 'fn main' crates | head -20",
            "git status && git log --oneline -5",
            "git -C ../other diff HEAD~1 --stat",
            "cd crates/ui && git diff",
            "find . -name '*.rs' -not -path './target/*' | wc -l",
            "grep -r TODO src 2>/dev/null | sort | uniq -c",
            "ls; pwd; whoami",
            "git branch -a",
            "git config --get user.name",
            "wc -l < Cargo.toml",
            "date +%Y-%m-%d",
            "echo \"path is $HOME\"",
        ] {
            assert!(is_read_only(c), "should be read-only: {c}");
        }
    }

    #[test]
    fn writes_network_and_anything_unknown_still_ask() {
        for c in [
            "rm -rf target",
            "ls > files.txt",
            "cat a >> b",
            "echo hi | tee out.txt",
            "curl -s https://api.github.com/users/x",
            "gh pr list",
            "git push",
            "git branch new-feature",
            "git config user.name x",
            "git diff --output=patch.diff",
            "git stash",
            "find . -name '*.tmp' -delete",
            "find . -exec rm {} ;",
            "rg --pre ./script.sh pattern",
            "sort -o sorted.txt input",
            "uniq in.txt out.txt",
            "date -s '2020-01-01'",
            "ls && rm x",
            "cat $(which ls)",
            "echo `whoami`",
            "ls | sh",
            "sleep 100 &",
            "(cd /tmp && ls)",
            "FOO=1 ls",
            "env",
            "sed -i s/a/b/ f",
            "cargo build",
            "cat <<EOF",
            "",
            "ls |",
        ] {
            assert!(!is_read_only(c), "should ask: {c}");
        }
    }
}
