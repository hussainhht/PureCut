# Profanity lexicons

These files contain offensive words in plain text. They exist only so that PureCut can find and
remove them. They are data files, not output: PureCut never prints a matched word in full.

The lists are PureCut's own curation. Coverage was cross-checked against `dsojevic/profanity-list` (MIT),
`aashahin/profanity-i18n` (MIT) and LDNOOBW (CC-BY-4.0); see `docs/RESEARCH.md`.

Entry fields:

| Field | Meaning |
|---|---|
| `f` | base forms, already in normalised spelling (see `textnorm.py`) |
| `m` | `word` exact token, `stem` token starting with the form plus a known suffix, `infix` anywhere inside a token, `phrase` consecutive tokens |
| `c` | category: `obscenity`, `sexual`, `slur`, `insult`, `curse` |
| `k` | certainty: `strong`, or `context` for words that also have an innocent meaning |
| `d` | for `context` words with no supporting cue: `flag` (censor and flag) or `ignore` (treat as literal) |
| `cue` | regular expressions on the surrounding words that make a `context` word offensive |
| `not` | regular expressions on the surrounding words that make it innocent |
| `dial` | dialect tags, for documentation |
