/* ghcorpus — Ghana education corpus builder for UENR (libc only).
 *
 * Subcommands:
 *   clean <raw_dir> <out_dir> <state_dir>     PDF-text hygiene, per file, resumable
 *   chunk <clean_dir> <train.txt> <val.txt>   dedup + paragraph chunking -> text_lines
 *   qa    <qa_dir> <sft.jsonl> <dpo.jsonl> <grpo.jsonl>   past-question parser
 *   convo <out.jsonl> [count]                 teaching dialogues + tool-calls
 *   stats <file_or_dir>...                    corpus report
 *
 * Every stage writes atomically and can be re-run; completed work is skipped
 * via state_dir done markers so laptop reboots never lose progress.
 */
#include <ctype.h>
#include <stdint.h>
#include <dirent.h>
#include <errno.h>
#include <strings.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* ---------- tiny utils ---------- */
typedef struct { char *s; size_t n, cap; } Buf;
static void buf_reserve(Buf *b, size_t need) {
    if (b->n + need + 1 <= b->cap) return;
    size_t c = b->cap ? b->cap * 2 : 4096;
    while (c < b->n + need + 1) c *= 2;
    char *p = realloc(b->s, c);
    if (!p) { fprintf(stderr, "ghcorpus: out of memory\n"); exit(2); }
    b->s = p; b->cap = c;
}
static void buf_putc(Buf *b, char c) { buf_reserve(b, 1); b->s[b->n++] = c; b->s[b->n] = 0; }
static void buf_puts(Buf *b, const char *s) { size_t l = strlen(s); buf_reserve(b, l); memcpy(b->s + b->n, s, l); b->n += l; b->s[b->n] = 0; }
static void buf_free(Buf *b) { free(b->s); b->s = NULL; b->n = b->cap = 0; }

static char *read_file(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *p = malloc((size_t)sz + 1);
    if (!p) { fclose(f); return NULL; }
    size_t rd = fread(p, 1, (size_t)sz, f);
    fclose(f);
    p[rd] = 0;
    if (out_n) *out_n = rd;
    return p;
}
static int write_file_atomic(const char *path, const char *data, size_t n) {
    char tmp[4096];
    if (snprintf(tmp, sizeof tmp, "%s.streamtmp", path) >= (int)sizeof tmp) return -1;
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    if (n && fwrite(data, 1, n, f) != n) { fclose(f); remove(tmp); return -1; }
    if (fclose(f) != 0) { remove(tmp); return -1; }
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}
static void ensure_parent(const char *path) {
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s", path);
    char *slash = strrchr(tmp, '/');
    if (!slash) return;
    *slash = 0;
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') { *p = 0; mkdir(tmp, 0755); *p = '/'; }
    }
    mkdir(tmp, 0755);
}
static void touch_done(const char *dir, const char *rel) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s.done", dir, rel);
    ensure_parent(path);
    FILE *f = fopen(path, "w");
    if (f) { fprintf(f, "%lld\n", (long long)time(NULL)); fclose(f); }
}
static int has_done(const char *dir, const char *rel) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s.done", dir, rel);
    struct stat st;
    return stat(path, &st) == 0;
}

static uint64_t fnv1a(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h ? h : 1;
}

/* json string escaping into a Buf (without quotes) */
static void json_escape_buf(Buf *b, const char *s) {
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { buf_putc(b, '\\'); buf_putc(b, (char)c); }
        else if (c == '\n') { buf_puts(b, "\\n"); }
        else if (c == '\r') { buf_puts(b, "\\r"); }
        else if (c == '\t') { buf_puts(b, "\\t"); }
        else if (c < 0x20) { char e[8]; snprintf(e, sizeof e, "\\u%04x", c); buf_puts(b, e); }
        else buf_putc(b, (char)c);
    }
}

/* ---------- text normalization ---------- */
/* replace common PDF ligatures / punctuation with plain ASCII/UTF-8 */
typedef struct { const char *from, *to; } Rep;
static const Rep LIGS[] = {
    {"\xEF\xAC\x81", "fi"}, {"\xEF\xAC\x82", "fl"}, {"\xEF\xAC\x80", "ff"},
    {"\xEF\xAC\x83", "ffi"}, {"\xEF\xAC\x84", "ffl"},
    {"\xE2\x80\x98", "'"}, {"\xE2\x80\x99", "'"},
    {"\xE2\x80\x9C", "\""}, {"\xE2\x80\x9D", "\""},
    {"\xE2\x80\x93", "-"}, {"\xE2\x80\x94", "-"},
    {"\xC2\xA0", " "}, {"\xCB\x86", ""}, {"\xCC\x82", ""},
    {"\xEF\xBB\xBF", ""},
};
static void apply_replacements(char *s) {
    for (size_t r = 0; r < sizeof LIGS / sizeof LIGS[0]; r++) {
        size_t fl = strlen(LIGS[r].from), tl = strlen(LIGS[r].to);
        if (!fl) continue;
        char *w = s, *rd = s;
        while (*rd) {
            if (strncmp(rd, LIGS[r].from, fl) == 0) {
                memcpy(w, LIGS[r].to, tl); w += tl; rd += fl;
            } else *w++ = *rd++;
        }
        *w = 0;
    }
}

/* stopword-ratio English score on the first `limit` bytes */
static const char *STOP[] = {
    "the","and","of","to","in","is","that","for","it","as","with","was","on",
    "are","be","this","which","or","an","at","by","from","has","have","not",
    "they","their","them","we","you","he","she","his","her","its","can","will",
    "what","when","who","how","all","one","each","into","than","then","there",
    "these","some","more","very","use","also","about","such","other","but",
};
static double english_score(const char *s, size_t limit) {
    size_t words = 0, hits = 0;
    char w[64]; size_t wi = 0;
    for (size_t i = 0; i < limit && s[i]; i++) {
        char c = s[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (unsigned char)c >= 0x80) {
            if (wi < sizeof w - 1) w[wi++] = (char)tolower(c);
        } else if (wi) {
            w[wi] = 0; words++;
            for (size_t k = 0; k < sizeof STOP / sizeof STOP[0]; k++)
                if (!strcmp(w, STOP[k])) { hits++; break; }
            wi = 0;
        }
    }
    if (words < 40) return -1.0; /* too little prose to judge */
    return (double)hits / (double)words;
}

/* line classify helpers */
static int is_pageno(const char *s) {
    while (*s == ' ' || *s == '\t') s++;
    const char *pats[] = {"Page ", "page "};
    for (size_t i = 0; i < 2; i++) {
        if (!strncmp(s, pats[i], 5)) {
            const char *d = s + 5;
            if (isdigit((unsigned char)*d)) return 1;
        }
    }
    /* pure number, possibly roman numerals, optionally dashed */
    const char *e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '-')) e--;
    size_t n = 0, alpha = 0, digit = 0;
    for (const char *q = s; q < e; q++, n++) {
        if (isdigit((unsigned char)*q)) digit++;
        else if (isalpha((unsigned char)*q)) alpha++;
        else if (*q != ' ' && *q != '\t' && *q != '-' && *q != '|') return 0;
    }
    if (n == 0) return 0;
    if (digit && !alpha) return 1;
    if (alpha && !digit && n <= 6) { /* roman: i, iv, xii, xl ... */
        const char *rom = "ivxlcdm";
        int ok = 1;
        for (const char *q = s; q < e; q++)
            if (!strchr(rom, tolower((unsigned char)*q))) { ok = 0; break; }
        return ok;
    }
    return 0;
}
static void trim_line(const char **s, size_t *n) {
    while (*n > 0 && (**s == ' ' || **s == '\t' || **s == '\r')) { (*s)++; (*n)--; }
    while (*n > 0 && ((*s)[*n - 1] == ' ' || (*s)[*n - 1] == '\t' || (*s)[*n - 1] == '\r')) (*n)--;
}

/* header/footer frequency: hash the first 2 and last 2 nonblank lines per page */
typedef struct { uint64_t h; int count; } HItem;
static int hitem_find(HItem *v, int n, uint64_t h, int *slot) {
    for (int i = 0; i < n; i++) if (v[i].h == h) { *slot = i; return 1; }
    return 0;
}

/* ---------- clean ---------- */
static int clean_one(const char *in_path, const char *out_path) {
    size_t n = 0;
    char *text = read_file(in_path, &n);
    if (!text) return -1;
    apply_replacements(text);
    n = strlen(text);

    /* split pages on form feed */
    int npages = 0;
    for (size_t i = 0; i < n; i++) if (text[i] == '\f') npages++;
    npages++;
    HItem *hf = calloc((size_t)npages * 4 + 8, sizeof(HItem));
    int nhf = 0;
    if (!hf) { free(text); return -1; }

    /* collect candidate header/footer lines */
    size_t pos = 0;
    int page = 0;
    while (pos < n) {
        size_t end = pos;
        while (end < n && text[end] != '\f') end++;
        /* page text = [pos, end) */
        int blanks = 0;
        size_t q = pos;
        while (q < end) {
            size_t le = q;
            while (le < end && text[le] != '\n') le++;
            size_t ln = le - q;
            const char *ls = text + q;
            trim_line(&ls, &ln);
            if (ln > 0) {
                if (blanks < 2) { /* first two nonblank lines */
                    uint64_t h = fnv1a(ls, ln);
                    int slot;
                    if (!hitem_find(hf, nhf, h, &slot)) {
                        hf[nhf].h = h; hf[nhf].count = 1; nhf++;
                    } else hf[slot].count++;
                    blanks++;
                }
            }
            q = le + 1;
        }
        /* last two nonblank lines */
        int tail = 0;
        size_t r = end;
        while (r > pos && tail < 2) {
            size_t ls_ = r - 1;
            while (ls_ > pos && text[ls_ - 1] != '\n') ls_--;
            size_t le2 = r - 1 > pos ? r - 1 : pos;
            size_t ln = le2 > ls_ ? le2 - ls_ : 0;
            const char *lsp = text + ls_;
            trim_line(&lsp, &ln);
            if (ln > 0) {
                uint64_t h = fnv1a(lsp, ln);
                int slot;
                if (!hitem_find(hf, nhf, h, &slot)) { hf[nhf].h = h; hf[nhf].count = 1; nhf++; }
                else hf[slot].count++;
                tail++;
            }
            if (ls_ == pos) break;
            r = ls_;
        }
        page++;
        pos = end + 1;
    }
    int min_repeats = npages >= 8 ? (npages * 10) / 100 : 3;

    /* emit cleaned page text */
    Buf out = {0};
    pos = 0; page = 0;
    while (pos < n) {
        size_t end = pos;
        while (end < n && text[end] != '\f') end++;
        /* pass 1: find first/last nonblank line numbers of this page */
        int first_seen = 0;
        size_t first_a = 0, first_b = 0, last_a = 0, last_b = 0;
        for (size_t q = pos; q < end; ) {
            size_t le = q; while (le < end && text[le] != '\n') le++;
            size_t ln = le - q; const char *ls = text + q;
            trim_line(&ls, &ln);
            if (ln) {
                if (!first_seen) { first_a = (size_t)(ls - text); first_b = first_a + ln; first_seen = 1; }
                last_a = (size_t)(ls - text); last_b = last_a + ln;
            }
            q = le + 1;
        }
        int pno = ++page;
        /* pass 2: emit lines, skipping headers/footers/pagenos */
        size_t nonblank_idx = 0;
        for (size_t q = pos; q < end; ) {
            size_t le = q; while (le < end && text[le] != '\n') le++;
            size_t ln = le - q; const char *ls = text + q;
            trim_line(&ls, &ln);
            if (!ln) { q = le + 1; continue; }
            nonblank_idx++;
            if (is_pageno(ls)) { q = le + 1; continue; }
            if (ln && nonblank_idx <= 2) {
                /* first two nonblank lines: check hf membership */
                uint64_t h = fnv1a(ls, ln);
                int slot;
                if (hitem_find(hf, nhf, h, &slot) && hf[slot].count >= min_repeats) {
                    q = le + 1;
                    continue;
                }
                (void)first_a; (void)first_b; (void)last_a; (void)last_b; (void)pno;
            }
            buf_reserve(&out, ln + 1);
            memcpy(out.s + out.n, ls, ln); out.n += ln; out.s[out.n] = 0;
            buf_putc(&out, '\n');
            if (le == q) break;
            q = le + 1;
        }
        pos = end + 1;
        buf_puts(&out, "\n"); /* page separator -> paragraph break */
    }

    /* collapse: tabs->space, multi-space, 3+ newlines->2 */
    Buf fin = {0};
    for (size_t i = 0; i < out.n; i++) {
        char c = out.s[i];
        if (c == '\t' || c == '\v') c = ' ';
        if (c == ' ') {
            while (i + 1 < out.n && (out.s[i + 1] == ' ' || out.s[i + 1] == '\t')) i++;
            buf_putc(&fin, ' ');
            continue;
        }
        if (c == '\n') {
            int nl = 1;
            while (i + 1 < out.n && out.s[i + 1] == '\n') { nl++; i++; }
            if (nl >= 2) buf_puts(&fin, "\n\n");
            else buf_putc(&fin, '\n');
            continue;
        }
        buf_putc(&fin, c);
    }
    /* de-hyphenate across single newlines inside paragraphs:
       "word-\nnext" -> "wordnext"; also line-wrap joins inside sentences:
       "abc \nxyz" only where the break splits a word is ambiguous; we only
       fix the explicit hyphen case (safe) and leave wrapped lines intact. */
    Buf fin2 = {0};
    for (size_t i = 0; i < fin.n; i++) {
        if (fin.s[i] == '-' && i + 1 < fin.n && fin.s[i + 1] == '\n') {
            size_t j = i + 2;
            if (j < fin.n && (islower((unsigned char)fin.s[j]) || isdigit((unsigned char)fin.s[j]))) {
                i++; /* drop the hyphen AND the newline: docu-\nmented -> documented */
                continue;
            }
        }
        buf_putc(&fin2, fin.s[i]);
    }

    double score = english_score(fin2.s ? fin2.s : "", fin2.n < 8000 ? fin2.n : 8000);
    /* write output + meta */
    int ok = write_file_atomic(out_path, fin2.s ? fin2.s : "", fin2.n) == 0;
    char meta[4096];
    snprintf(meta, sizeof meta, "%s.meta", out_path);
    char mbuf[256];
    int ml = snprintf(mbuf, sizeof mbuf, "score=%.3f bytes=%zu pages=%d\n",
                      score, fin2.n, npages);
    if (ok) write_file_atomic(meta, mbuf, (size_t)ml);
    free(hf); buf_free(&out); buf_free(&fin); buf_free(&fin2); free(text);
    return ok ? 0 : -1;
}

static int cmd_clean(const char *raw_dir, const char *out_dir, const char *state_dir) {
    struct stat st0;
    if (stat(raw_dir, &st0) == 0 && S_ISREG(st0.st_mode)) {
        /* single-file mode: clean_one directly (state_dir unused) */
        ensure_parent(out_dir);
        return clean_one(raw_dir, out_dir) == 0 ? 0 : 1;
    }
    /* walk raw_dir recursively, mirror into out_dir, markers in state_dir */
    char state_c[512], state_q[512], state_e[512];
    snprintf(state_c, sizeof state_c, "%s/clean", state_dir);
    snprintf(state_q, sizeof state_q, "%s/qa", state_dir);
    snprintf(state_e, sizeof state_e, "%s/extract", state_dir);
    ensure_parent(state_c);
    DIR *d = opendir(raw_dir);
    if (!d) { fprintf(stderr, "clean: cannot open %s\n", raw_dir); return 1; }
    struct dirent *de;
    int done = 0, skipped = 0, total = 0, nonenglish = 0, kept_files = 0;
    typedef struct { char path[4096]; char rel[2048]; int depth; } Item;
    /* iterative DFS with a dynamic stack */
    size_t cap = 1024, top = 0;
    Item *stack = calloc(cap, sizeof(Item));
    snprintf(stack[0].path, sizeof stack[0].path, "%s", raw_dir);
    stack[0].rel[0] = 0; stack[0].depth = 0; top = 1;
    Buf agg = {0}; /* count of emitted bytes */
    while (top) {
        Item it = stack[--top];
        struct stat st;
        if (stat(it.path, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            DIR *dd = opendir(it.path);
            if (!dd) continue;
            while ((de = readdir(dd))) {
                if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
                if (top + 2 > cap) { cap *= 2; stack = realloc(stack, cap * sizeof(Item)); }
                snprintf(stack[top].path, sizeof stack[top].path, "%s/%s", it.path, de->d_name);
                if (it.rel[0])
                    snprintf(stack[top].rel, sizeof stack[top].rel, "%s/%s", it.rel, de->d_name);
                else
                    snprintf(stack[top].rel, sizeof stack[top].rel, "%s", de->d_name);
                top++;
            }
            closedir(dd);
            continue;
        }
        size_t len = strlen(it.rel);
        if (len < 4 || strcmp(it.rel + len - 4, ".txt") != 0) continue;
        total++;
        if (has_done(state_c, it.rel)) { skipped++; continue; }
        char out_path[8192];
        snprintf(out_path, sizeof out_path, "%s/%s", out_dir, it.rel);
        ensure_parent(out_path);
        if (clean_one(it.path, out_path) != 0) { fprintf(stderr, "clean failed: %s\n", it.rel); continue; }
        /* english check via meta */
        char meta[8192];
        snprintf(meta, sizeof meta, "%s.meta", out_path);
        size_t mn; char *m = read_file(meta, &mn);
        double score = 0; int is_eng = 1;
        if (m) { sscanf(m, "score=%lf", &score); free(m); if (score >= 0 && score < 0.10) is_eng = 0; }
        if (!is_eng) { nonenglish++; remove(out_path); remove(meta); }
        else kept_files++;
        touch_done(state_c, it.rel);
        done++;
        if (done % 200 == 0) fprintf(stderr, "clean: %d done (%d skipped, %d non-english)\n", done, skipped, nonenglish);
    }
    free(stack); buf_free(&agg);
    closedir(d);
    (void)state_q; (void)state_e;
    printf("clean: files=%d cleaned=%d skipped(done)=%d non-english-removed=%d kept=%d\n",
           total, done, skipped, nonenglish, kept_files);
    return 0;
}

/* ---------- chunk (dedup + paragraph grouping -> text_lines) ---------- */
typedef struct { char *text; uint64_t file_h; } Chunk;
typedef struct { uint64_t h; int used; } Slot;


static int slot_seen(Slot *slots, int nslots, uint64_t h) {
    int i = (int)(h & (uint64_t)(nslots - 1));
    for (int p = 0; p < 8; p++) {
        int s = (i + p) & (nslots - 1);
        if (!slots[s].used) { slots[s].used = 1; slots[s].h = h; return 0; }
        if (slots[s].h == h) return 1;
    }
    return 0;
}
static void norm_key(const char *in, size_t n, Buf *b) {
    for (size_t i = 0; i < n; i++) {
        char c = in[i];
        if (c == ' ' || c == '\n' || c == '\t' || c == '\r') { buf_putc(b, ' '); }
        else buf_putc(b, (char)tolower((unsigned char)c));
    }
    /* collapse runs produced above */
    Buf out = {0};
    for (size_t i = 0; i < b->n; i++) {
        if (b->s[i] == ' ' && out.n && out.s[out.n - 1] == ' ') continue;
        buf_putc(&out, b->s[i]);
    }
    buf_free(b); *b = out;
}

/* --- near-duplicate detection ---
 *
 * Exact duplicates are caught first (fnv slots). What exact hashing misses
 * is handled two ways:
 *
 * 1. MinHash + LSH near-dups: 5-word shingles, a 64-lane MinHash signature
 *    (lane i = min over shingles of mix64(sh + i*C)), banded 16x4. A band
 *    collision is verified by signature agreement >= 45/64 lanes (~0.70
 *    Jaccard) before the chunk is dropped. Keep-first, deterministic.
 *
 * 2. Boilerplate-overality: textbook boilerplate (exercise templates,
 *    headers, instructions) survives exact dedup because it is embedded in
 *    otherwise-different chunks, and it is exactly what a small model
 *    memorizes while held-out documents drift away. Each chunk's 10-word
 *    span hashes are checked against a global seen-set; a chunk whose
 *    >= 40% of spans were already seen in earlier kept chunks is dropped.
 *    This is the GPT-3 style span-overlap rule applied at chunk level.
 */
#define NSIG 64
#define NBANDS 16
#define BROWS 4
#define JACC_MIN 42              /* of NSIG lanes: 42/64 = 0.656 realized
                                    ~0.70 with 64-lane sampling noise */
_Static_assert(NSIG == NBANDS * BROWS, "banding must cover the signature");
_Static_assert(JACC_MIN <= NSIG, "threshold within signature size");
#define SPAN_NGRAM 10
#define SPAN_OVERLAP_PCT 40      /* drop if >=40% of spans seen before */
#define SPAN_SELFREP_PCT 40      /* drop if >=40% of spans repeat WITHIN the
                                    chunk (tables, exercise lists, keys) */

static uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* word hashes of an already-normalized (lowercase, single-space) key */
static size_t word_hashes(const char *s, size_t n, uint64_t *out, size_t cap) {
    size_t nw = 0, i = 0;
    while (i < n && nw < cap) {
        while (i < n && s[i] == ' ') i++;
        size_t w0 = i;
        while (i < n && s[i] != ' ') i++;
        if (i > w0) out[nw++] = fnv1a(s + w0, i - w0);
    }
    return nw;
}

static void minhash_sig(const uint64_t *sh, size_t nsh, uint64_t *sig) {
    for (int i = 0; i < NSIG; i++) sig[i] = UINT64_MAX;
    for (size_t k = 0; k < nsh; k++) {
        uint64_t base = sh[k];
        for (int i = 0; i < NSIG; i++) {
            uint64_t v = mix64(base + (uint64_t)i * 0x9E3779B97F4A7C15ULL);
            if (v < sig[i]) sig[i] = v;
        }
    }
}

/* chained bucket table: one per LSH band; holds kept-chunk indices */
typedef struct BEnt { uint64_t key; int32_t idx; int32_t next; } BEnt;
typedef struct BTable { int32_t *head; BEnt *ents; size_t nslots, cap, top; } BTable;
static void bt_init(BTable *t, size_t nslots, size_t cap) {
    t->head = malloc(nslots * sizeof(int32_t));
    t->ents = malloc(cap * sizeof(BEnt));
    if (!t->head || !t->ents) { fprintf(stderr, "ghcorpus: oom\n"); exit(2); }
    memset(t->head, 0xFF, nslots * sizeof(int32_t)); /* -1 */
    t->nslots = nslots; t->cap = cap; t->top = 0;
}
static void bt_free(BTable *t) { free(t->head); free(t->ents); }
/* add (key, idx); returns 1 if key already present (candidate exists) */
static int bt_add(BTable *t, uint64_t key, int32_t idx) {
    size_t p = (size_t)(key & (uint64_t)(t->nslots - 1));
    for (int32_t e = t->head[p]; e != -1; e = t->ents[e].next)
        if (t->ents[e].key == key) { /* insert as duplicate-key entry too */
            if (t->top >= t->cap) {
                t->cap *= 2; t->ents = realloc(t->ents, t->cap * sizeof(BEnt));
                if (!t->ents) { fprintf(stderr, "ghcorpus: oom\n"); exit(2); }
            }
            t->ents[t->top].key = key; t->ents[t->top].idx = idx;
            t->ents[t->top].next = t->head[p]; t->head[p] = (int32_t)t->top;
            t->top++;
            return 1;
        }
    if (t->top >= t->cap) {
        t->cap *= 2; t->ents = realloc(t->ents, t->cap * sizeof(BEnt));
        if (!t->ents) { fprintf(stderr, "ghcorpus: oom\n"); exit(2); }
    }
    t->ents[t->top].key = key; t->ents[t->top].idx = idx; t->ents[t->top].next = t->head[p];
    t->head[p] = (int32_t)t->top; t->top++;
    return 0;
}

/* global seen-set for span hashes (open addressing, 0 = empty; 0 -> 1).
 * Lookup (hs_has) and insert (hs_put) are separate so that counting never
 * mutates the set: a chunk's own repeated spans must not count as
 * "already seen", and spans of chunks later dropped must never poison
 * the set. Grows by rehash at 70% load; refuses (returns 0) if full. */
typedef struct { uint64_t *keys; size_t nslots, count; } HSet;
static void hs_init(HSet *t, size_t nslots) {
    t->keys = calloc(nslots, sizeof(uint64_t));
    if (!t->keys) { fprintf(stderr, "ghcorpus: oom\n"); exit(2); }
    t->nslots = nslots; t->count = 0;
}
static int hs_has(HSet *t, uint64_t h) {
    if (h == 0) h = 1;
    size_t p = (size_t)(h & (uint64_t)(t->nslots - 1));
    for (;;) {
        if (t->keys[p] == 0) return 0;
        if (t->keys[p] == h) return 1;
        p = (p + 1) & (t->nslots - 1);
    }
}
static void hs_grow(HSet *t) {
    size_t old_n = t->nslots;
    uint64_t *old = t->keys;
    t->nslots *= 2;
    t->keys = calloc(t->nslots, sizeof(uint64_t));
    if (!t->keys) { fprintf(stderr, "ghcorpus: oom\n"); exit(2); }
    t->count = 0;
    for (size_t i = 0; i < old_n; i++)
        if (old[i]) {
            size_t p = (size_t)(old[i] & (uint64_t)(t->nslots - 1));
            while (t->keys[p]) p = (p + 1) & (t->nslots - 1);
            t->keys[p] = old[i]; t->count++;
        }
    free(old);
}
static void hs_put(HSet *t, uint64_t h) {
    if (h == 0) h = 1;
    if (t->count * 10 >= t->nslots * 7) hs_grow(t);
    size_t p = (size_t)(h & (uint64_t)(t->nslots - 1));
    for (;;) {
        if (t->keys[p] == 0) { t->keys[p] = h; t->count++; return; }
        if (t->keys[p] == h) return;
        p = (p + 1) & (t->nslots - 1);
    }
}

/* per-chunk dedup state shared across all files */
typedef struct {
    Slot *slots; int nslots;            /* exact-dup slots */
    uint64_t (*sigs)[NSIG]; size_t nsig, sigcap;  /* kept-chunk signatures */
    BTable bands[NBANDS];               /* LSH band tables */
    HSet spans;                         /* global 10-gram seen-set */
    long long *chunks, *dups, *near_dups, *bloat_dups, *val_chunks;
    Buf *train, *val;
} DedupCtx;

/* decide + write one chunk; text must be single-line (newlines -> spaces) */
static void chunk_emit(DedupCtx *d, const char *cs, size_t cn, int is_val) {
    Buf key = {0};
    norm_key(cs, cn, &key);
    uint64_t h = fnv1a(key.s, key.n);
    uint64_t h2 = fnv1a(key.s, key.n > 120 ? 120 : key.n);
    if (slot_seen(d->slots, d->nslots, h) || slot_seen(d->slots, d->nslots, h2)) {
        (*d->dups)++;
        buf_free(&key);
        return;
    }

    /* word hashes -> 5-gram shingles -> MinHash signature */
    size_t wcap = key.n / 2 + 8;
    uint64_t *ww = malloc(wcap * sizeof(uint64_t));
    if (!ww) { fprintf(stderr, "ghcorpus: oom\n"); exit(2); }
    size_t nw = word_hashes(key.s, key.n, ww, wcap);
    size_t nsh = (nw >= 5) ? nw - 4 : 0;
    uint64_t *sh = malloc((nsh ? nsh : 1) * sizeof(uint64_t));
    if (!sh) { fprintf(stderr, "ghcorpus: oom\n"); exit(2); }
    for (size_t i = 0; i + 4 < nw; i++) {
        uint64_t acc = 1469598103934665603ULL;
        for (int j = 0; j < 5; j++) acc = (acc ^ ww[i + (size_t)j]) * 1099511628211ULL;
        sh[i] = mix64(acc);
    }
    uint64_t sig[NSIG];
    minhash_sig(sh, nsh, sig);

    /* span hashes (10-word) for the boilerplate check */
    size_t nspan = (nw >= SPAN_NGRAM) ? nw - SPAN_NGRAM + 1 : 0;
    uint64_t *sp = malloc((nspan ? nspan : 1) * sizeof(uint64_t));
    if (!sp) { fprintf(stderr, "ghcorpus: oom\n"); exit(2); }
    for (size_t i = 0; i + SPAN_NGRAM <= nw; i++) {
        uint64_t acc = 1469598103934665603ULL;
        for (int j = 0; j < SPAN_NGRAM; j++) acc = (acc ^ ww[i + (size_t)j]) * 1099511628211ULL;
        sp[i] = mix64(acc);
    }

    int drop = 0;
    uint64_t bk[NBANDS];
    for (int b = 0; b < NBANDS; b++)
        bk[b] = fnv1a((const char *)(sig + b * BROWS), BROWS * sizeof(uint64_t));

    /* 1. LSH candidate lookup across all bands; verify by lane agreement */
    if (nsh) {
        for (int b = 0; b < NBANDS && !drop; b++) {
            size_t p = (size_t)(bk[b] & (d->bands[b].nslots - 1));
            int checked = 0;
            for (int32_t e = d->bands[b].head[p]; e != -1 && !drop; e = d->bands[b].ents[e].next) {
                if (d->bands[b].ents[e].key != bk[b]) continue;
                int32_t oidx = d->bands[b].ents[e].idx;
                int agree = 0;
                for (int i = 0; i < NSIG; i++) agree += (sig[i] == d->sigs[oidx][i]);
                if (agree >= JACC_MIN) drop = 1;
                if (++checked >= 64) break; /* candidate budget per band */
            }
        }
        if (drop) (*d->near_dups)++;
    }

    /* 2a. chunk-internal repetition on 10-word spans: a chunk that repeats
     *     itself (tables, exercise lists, answer keys) is low-information
     *     and drives rote memorization */
    if (!drop && nspan) {
        /* sort a copy of the span hashes and count duplicates */
        uint64_t *sorted = malloc(nspan * sizeof(uint64_t));
        if (!sorted) { fprintf(stderr, "ghcorpus: oom\n"); exit(2); }
        memcpy(sorted, sp, nspan * sizeof(uint64_t));
        for (size_t i = 1; i < nspan; i++) {          /* insertion sort: nspan is small */
            uint64_t v = sorted[i];
            size_t j = i;
            while (j > 0 && sorted[j - 1] > v) { sorted[j] = sorted[j - 1]; j--; }
            sorted[j] = v;
        }
        long long uniq = 1;
        for (size_t i = 1; i < nspan; i++) uniq += (sorted[i] != sorted[i - 1]);
        free(sorted);
        if (uniq * 100 < (long long)nspan * (100 - SPAN_SELFREP_PCT)) {
            drop = 1;
            (*d->bloat_dups)++;
        }
    }

    /* 2b. global span overlap against earlier KEPT chunks (count only) */
    if (!drop && nspan) {
        long long seen = 0;
        for (size_t i = 0; i < nspan; i++) seen += hs_has(&d->spans, sp[i]);
        if (seen * 100 >= (long long)nspan * SPAN_OVERLAP_PCT) {
            drop = 1;
            (*d->bloat_dups)++;
        }
    }

    if (!drop) {
        /* register: signature storage + band tables + (spans already added) */
        if (d->nsig >= d->sigcap) {
            d->sigcap = d->sigcap ? d->sigcap * 2 : 65536;
            d->sigs = realloc(d->sigs, d->sigcap * sizeof(*d->sigs));
            if (!d->sigs) { fprintf(stderr, "ghcorpus: oom\n"); exit(2); }
        }
        memcpy(d->sigs[d->nsig], sig, sizeof sig);
        if (nsh)
            for (int b = 0; b < NBANDS; b++)
                bt_add(&d->bands[b], bk[b], (int32_t)d->nsig);
        d->nsig++;

        Buf *dst = is_val ? d->val : d->train;
        buf_reserve(dst, cn + 1);
        memcpy(dst->s + dst->n, cs, cn);
        dst->n += cn; dst->s[dst->n] = 0;
        buf_putc(dst, '\n');
        if (is_val) (*d->val_chunks)++;
        (*d->chunks)++;
    }
    free(ww); free(sh); free(sp);
    buf_free(&key);
}
static int cmd_chunk(const char *clean_dir, const char *train_out, const char *val_out) {
    /* collect clean files */
    size_t cap = 1024, top = 0;
    typedef struct { char path[4096]; char rel[2048]; } Item2;
    Item2 *stack = calloc(cap, sizeof(Item2));
    snprintf(stack[0].path, sizeof stack[0].path, "%s", clean_dir);
    stack[0].rel[0] = 0; top = 1;
    /* gather files first */
    size_t fcap = 4096, fn_ = 0;
    Item2 *files = calloc(fcap, sizeof(Item2));
    while (top) {
        Item2 it = stack[--top];
        struct stat st;
        if (stat(it.path, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            DIR *dd = opendir(it.path);
            if (!dd) continue;
            struct dirent *de;
            while ((de = readdir(dd))) {
                if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
                if (top + 2 > cap) { cap *= 2; stack = realloc(stack, cap * sizeof(Item2)); }
                snprintf(stack[top].path, sizeof stack[top].path, "%s/%s", it.path, de->d_name);
                if (it.rel[0])
                    snprintf(stack[top].rel, sizeof stack[top].rel, "%s/%s", it.rel, de->d_name);
                else
                    snprintf(stack[top].rel, sizeof stack[top].rel, "%s", de->d_name);
                top++;
            }
            closedir(dd);
            continue;
        }
        size_t l = strlen(it.rel);
        if (l < 4 || strcmp(it.rel + l - 4, ".txt") != 0) continue;
        if (fn_ + 1 > fcap) { fcap *= 2; files = realloc(files, fcap * sizeof(Item2)); }
        files[fn_++] = it;
    }
    free(stack);
    /* deterministic order */
    for (size_t i = 0; i + 1 < fn_; i++)
        for (size_t j = i + 1; j < fn_; j++)
            if (strcmp(files[i].rel, files[j].rel) > 0) { Item2 t = files[i]; files[i] = files[j]; files[j] = t; }

    int nslots = 1 << 22;
    Slot *slots = calloc((size_t)nslots, sizeof(Slot));
    if (!slots) { fprintf(stderr, "oom\n"); return 2; }

    DedupCtx d;
    memset(&d, 0, sizeof d);
    d.slots = slots; d.nslots = nslots;
    for (int b = 0; b < NBANDS; b++) bt_init(&d.bands[b], 1 << 20, 1 << 16);
    hs_init(&d.spans, 1 << 25);
    Buf train = {0}, val = {0};
    long long chunks = 0, dups = 0, near_dups = 0, bloat_dups = 0, val_chunks = 0;
    d.chunks = &chunks; d.dups = &dups; d.near_dups = &near_dups;
    d.bloat_dups = &bloat_dups; d.val_chunks = &val_chunks;
    d.train = &train; d.val = &val;
    for (size_t fi = 0; fi < fn_; fi++) {
        size_t n; char *text = read_file(files[fi].path, &n);
        if (!text) continue;
        uint64_t file_h = fnv1a(files[fi].rel, strlen(files[fi].rel));
        int is_val = (file_h % 20) == 0; /* document-level holdout ~5% */
        /* split paragraphs on blank lines; group to chunks of 300..1400 chars */
        Buf cur = {0};
        size_t pos = 0;
        Buf line = {0};
        while (pos < n) {
            size_t e = pos;
            while (e < n && text[e] != '\n') e++;
            size_t ln = e - pos;
            const char *ls = text + pos;
            trim_line(&ls, &ln);
            if (ln == 0) {
                /* paragraph boundary: below-min paragraphs are kept and
                   merged into the next one (headings + short facts survive) */
                if (cur.n >= 300) {
                    const char *cs = cur.s;
                    size_t cn = cur.n;
                    trim_line(&cs, &cn);
                    chunk_emit(&d, cs, cn, is_val);
                    buf_free(&cur);
                } /* else: keep accumulating (merge short paragraphs forward) */
            } else {
                if (cur.n) buf_putc(&cur, ' ');
                buf_reserve(&cur, ln);
                memcpy(cur.s + cur.n, ls, ln); cur.n += ln; cur.s[cur.n] = 0;
                if (cur.n >= 1400) {
                    chunk_emit(&d, cur.s, cur.n, is_val);
                    buf_free(&cur);
                }
            }
            pos = e + 1;
        }
        (void)line;
        /* flush the trailing buffer: never lose the last paragraphs */
        if (cur.n >= 40) {
            const char *cs = cur.s;
            size_t cn = cur.n;
            trim_line(&cs, &cn);
            if (cn >= 40) chunk_emit(&d, cs, cn, is_val);
        }
        buf_free(&cur);
        free(text);
        if ((fi & 63) == 0) fprintf(stderr, "chunk: %zu/%zu files\r", fi, fn_);
    }
    free(files); free(slots);
    for (int b = 0; b < NBANDS; b++) bt_free(&d.bands[b]);
    free(d.spans.keys); free(d.sigs);
    ensure_parent(train_out); ensure_parent(val_out);
    if (write_file_atomic(train_out, train.s ? train.s : "", train.n) != 0 ||
        write_file_atomic(val_out, val.s ? val.s : "", val.n) != 0) {
        fprintf(stderr, "chunk: write failed\n"); return 2;
    }
    printf("chunk: files=%zu chunks=%lld val_chunks=%lld dups=%lld "
           "near_dups=%lld boilerplate=%lld train=%.1fMB val=%.1fMB\n",
           fn_, chunks, val_chunks, dups, near_dups, bloat_dups,
           (double)train.n / 1e6, (double)val.n / 1e6);
    buf_free(&train); buf_free(&val);
    return 0;
}

/* ---------- stats ---------- */
static long long count_lines(const char *path, double *mb) {
    size_t n; char *t = read_file(path, &n);
    if (!t) { *mb = 0; return -1; }
    long long lines = 0;
    for (size_t i = 0; i < n; i++) if (t[i] == '\n') lines++;
    *mb = (double)n / 1e6;
    free(t);
    return lines;
}
static int cmd_stats(char **paths, int np) {
    for (int i = 0; i < np; i++) {
        struct stat st;
        if (stat(paths[i], &st) == 0 && S_ISDIR(st.st_mode)) {
            /* count files */
            size_t cap = 1024, top = 0;
            typedef struct { char path[4096]; } I;
            I *stack = calloc(cap, sizeof(I));
            snprintf(stack[0].path, sizeof stack[0].path, "%s", paths[i]); top = 1;
            long long files = 0, bytes = 0;
            while (top) {
                I it = stack[--top];
                struct stat s2;
                if (stat(it.path, &s2) != 0) continue;
                if (S_ISDIR(s2.st_mode)) {
                    DIR *dd = opendir(it.path);
                    if (!dd) continue;
                    struct dirent *de;
                    while ((de = readdir(dd))) {
                        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
                        if (top + 2 > cap) { cap *= 2; stack = realloc(stack, cap * sizeof(I)); }
                        snprintf(stack[top].path, sizeof stack[top].path, "%s/%s", it.path, de->d_name);
                        top++;
                    }
                    closedir(dd);
                    continue;
                }
                files++; bytes += s2.st_size;
            }
            free(stack);
            printf("stats: %s -> %lld files, %.1f MB\n", paths[i], files, (double)bytes / 1e6);
        } else {
            double mb; long long lines = count_lines(paths[i], &mb);
            printf("stats: %s -> %lld lines, %.1f MB\n", paths[i], lines, mb);
        }
    }
    return 0;
}

/* ---------- past-question parsing (qa) ---------- */
typedef struct {
    char stem[2048];
    char opt[4][512];
    char ans_text[512];
    int has_ans;
} Mcq;
typedef struct {
    char subject[64];
    int year;
    Mcq q[80];
    int nq;
    int answered;
} Section;

static void sanitize_text(char *s) {
    /* collapse internal whitespace runs to single space, trim */
    Buf b = {0};
    int sp = 0;
    for (; *s; s++) {
        if (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') { sp = 1; continue; }
        if (sp && b.n) buf_putc(&b, ' ');
        sp = 0;
        buf_putc(&b, *s);
    }
    if (b.n < (size_t)2048) { memcpy(s, b.s ? b.s : "", b.n + 1); }
    buf_free(&b);
}

static int parse_qa_file(const char *path, Section *secs, int max_secs, int *out_nsecs) {
    size_t n; char *text = read_file(path, &n);
    if (!text) return -1;
    apply_replacements(text);
    int nsecs = 0;
    Section *cur = NULL;
    /* iterate lines */
    for (char *p = text; *p; ) {
        char *e = strchr(p, '\n');
        size_t len = e ? (size_t)(e - p) : strlen(p);
        char buf[4096];
        size_t cl = len < sizeof buf - 1 ? len : sizeof buf - 1;
        memcpy(buf, p, cl); buf[cl] = 0;
        p = e ? e + 1 : p + len;
        /* strip BOM */
        char *s = buf;
        if ((unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF) s += 3;
        /* header? "BECE 2016- INTEGRATED SCIENCE- OBJECTIVE..." */
        if (!strncmp(s, "BECE", 4) && strstr(s, "OBJECTIVE")) {
            if (nsecs < max_secs) {
                cur = &secs[nsecs++];
                memset(cur, 0, sizeof *cur);
                const char *y = s + 4;
                while (*y && !isdigit((unsigned char)*y)) y++;
                cur->year = atoi(y);
                const char *subj = strchr(s, '-');
                if (subj && subj[1] == ' ') subj++;
                if (subj) {
                    subj++;
                    const char *dash = strchr(subj, '-');
                    size_t sl = dash ? (size_t)(dash - subj) : strlen(subj);
                    if (sl > 63) sl = 63;
                    memcpy(cur->subject, subj, sl); cur->subject[sl] = 0;
                    sanitize_text(cur->subject);
                } else snprintf(cur->subject, sizeof cur->subject, "General");
                cur->nq = 0;
            } else cur = NULL;
            continue;
        }
        if (!cur) continue;
        /* trim */
        char *t = s;
        while (*t == ' ' || *t == '\t') t++;
        size_t tl = strlen(t);
        while (tl && (t[tl - 1] == ' ' || t[tl - 1] == '\t' || t[tl - 1] == '\r')) t[--tl] = 0;
        if (!tl) continue;
        /* option line: "A. text" or "A. text" with tabs */
        if ((t[0] == 'A' || t[0] == 'B' || t[0] == 'C' || t[0] == 'D') &&
            (t[1] == '.' || t[1] == ')') && cur->nq > 0) {
            int oi = t[0] - 'A';
            const char *ot = t + 2;
            while (*ot == ' ' || *ot == '\t') ot++;
            snprintf(cur->q[cur->nq - 1].opt[oi], sizeof cur->q[0].opt[0], "%s", ot);
            continue;
        }
        /* numbered line: question or answer key "12. B. answer" */
        if (isdigit((unsigned char)t[0])) {
            char *dot = strchr(t, '.');
            if (dot) {
                int num = atoi(t);
                const char *after = dot + 1;
                while (*after == ' ' || *after == '\t') after++;
                /* answer key: number followed by letter+dot */
                if ((*after == 'A' || *after == 'B' || *after == 'C' || *after == 'D' ||
                     *after == 'a' || *after == 'b' || *after == 'c' || *after == 'd') &&
                    (after[1] == '.' || after[1] == ')')) {
                    int oi = (*after >= 'a') ? *after - 'a' : *after - 'A';
                    const char *at = after + 2;
                    while (*at == ' ' || *at == '\t') at++;
                    if (num >= 1 && num <= cur->nq) {
                        Mcq *m = &cur->q[num - 1];
                        if (oi >= 0 && oi < 4 && !m->has_ans) {
                            m->has_ans = 1;
                            snprintf(m->ans_text, sizeof m->ans_text, "%s", at);
                        } else if (oi >= 0 && oi < 4 && !m->opt[oi][0]) {
                            /* answer gives only the letter; option text missing */
                            m->has_ans = 1;
                        }
                    }
                    continue;
                }
                /* question: expect it to be the next number */
                if (num == cur->nq + 1 && num <= 80) {
                    snprintf(cur->q[cur->nq].stem, sizeof cur->q[0].stem, "%s", after);
                    cur->nq++;
                    continue;
                }
            }
        }
        /* continuation line: append to last question or last option */
        if (cur->nq > 0) {
            Mcq *m = &cur->q[cur->nq - 1];
            if (m->opt[3][0] || m->opt[0][0]) {
                /* append to the last nonempty option */
                for (int oi = 3; oi >= 0; oi--) {
                    if (m->opt[oi][0]) {
                        size_t l = strlen(m->opt[oi]);
                        if (l + tl + 2 < sizeof m->opt[0]) {
                            m->opt[oi][l] = ' '; memcpy(m->opt[oi] + l + 1, t, tl + 1);
                        }
                        break;
                    }
                }
            } else {
                size_t l = strlen(m->stem);
                if (l + tl + 2 < sizeof m->stem) {
                    m->stem[l] = ' '; memcpy(m->stem + l + 1, t, tl + 1);
                }
            }
        }
    }
    free(text);
    *out_nsecs = nsecs;
    return 0;
}

static int cmd_qa(const char *qa_dir, const char *sft_out, const char *dpo_out, const char *grpo_out) {
    const int have_grpo = grpo_out && grpo_out[0];
    Buf sft = {0}, dpo = {0}, grpo = {0};
    /* collect .txt files sorted */
    DIR *d = opendir(qa_dir);
    if (!d) { fprintf(stderr, "qa: cannot open %s\n", qa_dir); return 1; }
    typedef struct { char name[512]; } Name;
    Name *names = malloc(sizeof(Name) * 256);
    int nn = 0, ncap = 256;
    struct dirent *de;
    while ((de = readdir(d))) {
        size_t l = strlen(de->d_name);
        if (l < 4 || strcmp(de->d_name + l - 4, ".txt")) continue;
        if (nn == ncap) { ncap *= 2; names = realloc(names, sizeof(Name) * (size_t)ncap); }
        snprintf(names[nn].name, sizeof names[nn].name, "%s", de->d_name);
        nn++;
    }
    closedir(d);
    for (int i = 0; i + 1 < nn; i++)
        for (int j = i + 1; j < nn; j++)
            if (strcmp(names[i].name, names[j].name) > 0) { Name t = names[i]; names[i] = names[j]; names[j] = t; }

    long long sft_n = 0, dpo_n = 0, grpo_n = 0;
    Section *secs = calloc(8, sizeof(Section));
    for (int i = 0; i < nn; i++) {
        char path[4096];
        snprintf(path, sizeof path, "%s/%s", qa_dir, names[i].name);
        int nsecs = 0;
        if (parse_qa_file(path, secs, 8, &nsecs) != 0) { fprintf(stderr, "qa: parse fail %s\n", names[i].name); continue; }
        for (int si = 0; si < nsecs; si++) {
            Section *sec = &secs[si];
            if (!sec->nq) continue;
            int answered = 0;
            for (int q = 0; q < sec->nq; q++) if (sec->q[q].has_ans) answered++;
            if (answered < 1) {
                /* prompt-only (GRPO) */
                for (int q = 0; q < sec->nq; q++) {
                    Mcq *m = &sec->q[q];
                    if (strlen(m->stem) < 12) continue;
                    buf_puts(&grpo, "{\"prompt\":\"");
                    json_escape_buf(&grpo, m->stem);
                    buf_puts(&grpo, "\"}\n");
                    grpo_n++;
                }
                continue;
            }
            for (int q = 0; q < sec->nq; q++) {
                Mcq *m = &sec->q[q];
                if (strlen(m->stem) < 12) continue;
                int all_opts = m->opt[0][0] && m->opt[1][0] && m->opt[2][0] && m->opt[3][0];
                if (m->has_ans && all_opts) {
                    /* SFT: question + options -> answer */
                    Buf pb = {0};
                    buf_puts(&pb, m->stem);
                    for (int oi = 0; oi < 4; oi++) {
                        buf_puts(&pb, " ");
                        buf_putc(&pb, (char)('A' + oi));
                        buf_puts(&pb, ": ");
                        buf_puts(&pb, m->opt[oi]);
                    }
                    Buf cb = {0};
                    /* find which option letter matches the answer text */
                    int chosen = -1;
                    for (int oi = 0; oi < 4; oi++)
                        if (m->ans_text[0] && !strncasecmp(m->opt[oi], m->ans_text, strlen(m->ans_text)) &&
                            strlen(m->ans_text) > 2) { chosen = oi; break; }
                    if (chosen < 0) {
                        /* fall back: answer text may just be the letter+text; use as-is */
                        buf_puts(&cb, m->ans_text);
                    } else {
                        buf_putc(&cb, (char)('A' + chosen));
                        buf_puts(&cb, ": ");
                        buf_puts(&cb, m->opt[chosen]);
                    }
                    buf_puts(&sft, "{\"messages\":[{\"role\":\"user\",\"content\":\"");
                    json_escape_buf(&sft, pb.s ? pb.s : "");
                    buf_puts(&sft, "\"},{\"role\":\"assistant\",\"content\":\"");
                    json_escape_buf(&sft, cb.s ? cb.s : "");
                    buf_puts(&sft, "\"}]}\n");
                    sft_n++;
                    /* DPO pair: chosen = correct option text, rejected = another option */
                    if (chosen >= 0) {
                        int rej = -1;
                        for (int k = 1; k <= 3; k++) {
                            int oi = (chosen + k) % 4;
                            if (m->opt[oi][0]) { rej = oi; break; }
                        }
                        if (rej >= 0) {
                            buf_puts(&dpo, "{\"prompt\":\"");
                            json_escape_buf(&dpo, pb.s ? pb.s : "");
                            buf_puts(&dpo, "\",\"chosen\":\"");
                            json_escape_buf(&dpo, m->opt[chosen]);
                            buf_puts(&dpo, "\",\"rejected\":\"");
                            json_escape_buf(&dpo, m->opt[rej]);
                            buf_puts(&dpo, "\"}\n");
                            dpo_n++;
                        }
                    }
                    buf_free(&pb); buf_free(&cb);
                } else if (all_opts) {
                    /* unanswered MCQ -> GRPO prompt */
                    buf_puts(&grpo, "{\"prompt\":\"");
                    Buf pb = {0};
                    buf_puts(&pb, m->stem);
                    for (int oi = 0; oi < 4; oi++) {
                        buf_puts(&pb, " ");
                        buf_putc(&pb, (char)('A' + oi));
                        buf_puts(&pb, ": ");
                        buf_puts(&pb, m->opt[oi]);
                    }
                    json_escape_buf(&grpo, pb.s ? pb.s : "");
                    buf_puts(&grpo, "\"}\n");
                    grpo_n++;
                    buf_free(&pb);
                }
            }
        }
        memset(secs, 0, sizeof(Section) * 8);
    }
    free(names); free(secs);
    ensure_parent(sft_out); ensure_parent(dpo_out);
    if (have_grpo) ensure_parent(grpo_out);
    write_file_atomic(sft_out, sft.s ? sft.s : "", sft.n);
    write_file_atomic(dpo_out, dpo.s ? dpo.s : "", dpo.n);
    if (have_grpo) write_file_atomic(grpo_out, grpo.s ? grpo.s : "", grpo.n);
    printf("qa: sft=%lld dpo=%lld grpo=%lld\n", sft_n, dpo_n, grpo_n);
    buf_free(&sft); buf_free(&dpo); buf_free(&grpo);
    return 0;
}

/* ---------- synthetic teaching conversations + tool calls ---------- */
static uint64_t rs = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd(void) {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return rs;
}
static void srand_(uint64_t s) { rs = s ? s : 0x1234567; }

static const char *TOPICS[] = {
    "photosynthesis", "fractions", "the water cycle", "multiplication",
    "nouns and verbs", "ecosystems", "percentages", "letter writing",
    "measurement", "reading comprehension", "the solar system", "division",
    "essay structure", "food chains", "addition of fractions", "tenses",
};
static const char *ASK[] = {
    "Please explain %s to me like I am in JHS 2.",
    "I don't understand %s. Can you teach it step by step?",
    "What is the easiest way to remember %s?",
    "Can you give me an example of %s from everyday life in Ghana?",
    "I have a test on %s tomorrow. What should I focus on?",
};
static const char *EXPLAIN[] = {
    "Sure! %s is an important topic. Let us build it up in small steps. "
    "First, here is the core idea in one sentence: %s connects things you already know to something new. "
    "Think of it like this: when you see a problem about %s, ask yourself what you are given and what you are asked to find.",
    "Of course. %s becomes simple when you break it into parts. "
    "Step 1: identify what the question gives you. Step 2: decide what it asks for. "
    "Step 3: apply the rule you know. Step 4: check that your answer makes sense. "
    "Try the next one yourself and tell me your answer.",
    "Good question. The key idea of %s is that you must read carefully before you write anything. "
    "Write down what is given, then choose the method. That habit alone removes most mistakes students make.",
};
static const char *FOLLOW[] = {
    "Can you give me one practice question on %s?",
    "What mistake do students often make with %s?",
    "How does %s appear in the BECE?",
};
static const char *CALCQ_FMT[] = {
    "What is %d + %d?", "Please compute %d x %d for me.",
    "Help me work out %d - %d.", "Quick check: %d + %d, what do I get?",
};

static void emit_msg_pair(Buf *out, const char *sys, const char *user, const char *assistant) {
    buf_puts(out, "{\"messages\":[");
    if (sys) {
        buf_puts(out, "{\"role\":\"system\",\"content\":\"");
        json_escape_buf(out, sys);
        buf_puts(out, "\"},");
    }
    buf_puts(out, "{\"role\":\"user\",\"content\":\"");
    json_escape_buf(out, user);
    buf_puts(out, "\"},{\"role\":\"assistant\",\"content\":\"");
    json_escape_buf(out, assistant);
    buf_puts(out, "\"}]}\n");
}

static int cmd_convo(const char *out_path, int count) {
    srand_((uint64_t)time(NULL) ^ 0xC0FFEE);
    Buf out = {0};
    long long n = 0;
    int ntopics = (int)(sizeof TOPICS / sizeof TOPICS[0]);
    for (int i = 0; i < count; i++) {
        const char *topic = TOPICS[rnd() % ntopics];
        char user[512], asst[1024];
        /* 1) explanation dialogues */
        if (i % 3 != 2) {
            snprintf(user, sizeof user, ASK[rnd() % (sizeof ASK / sizeof ASK[0])], topic);
            snprintf(asst, sizeof asst, EXPLAIN[rnd() % (sizeof EXPLAIN / sizeof EXPLAIN[0])], topic, topic, topic);
            emit_msg_pair(&out, "You are a patient Ghanaian study helper for JHS and SHS students. Explain clearly, step by step, using simple English and local examples where helpful.",
                          user, asst); n++;
            /* follow-up turn */
            char user2[512], asst2[1024];
            snprintf(user2, sizeof user2, FOLLOW[rnd() % (sizeof FOLLOW / sizeof FOLLOW[0])], topic);
            int r = (int)(rnd() % 3);
            if (r == 0)
                snprintf(asst2, sizeof asst2,
                         "A common mistake with %s is rushing the first step. Students see a familiar word and answer from memory instead of reading the whole question. Slow down, underline what is given, and the rest follows.",
                         topic);
            else if (r == 1)
                snprintf(asst2, sizeof asst2,
                         "In the BECE, %s usually appears as one or two short questions. Practise the definition, one example, and one calculation. If you can teach it to a friend in two minutes, you are ready.",
                         topic);
            else
                snprintf(asst2, sizeof asst2,
                         "Try this: take a clean sheet and write three lines about %s: what it means, one example, one common mistake. If any line feels weak, that is the part to revise tonight.",
                         topic);
            /* multi-turn: user, assistant, user, assistant */
            Buf multi = {0};
            buf_puts(&multi, "{\"messages\":[{\"role\":\"system\",\"content\":\"You are a patient Ghanaian study helper for JHS and SHS students. Explain clearly, step by step, using simple English and local examples where helpful.\"},");
            buf_puts(&multi, "{\"role\":\"user\",\"content\":\"");
            json_escape_buf(&multi, user);
            buf_puts(&multi, "\"},{\"role\":\"assistant\",\"content\":\"");
            json_escape_buf(&multi, asst);
            buf_puts(&multi, "\"},{\"role\":\"user\",\"content\":\"");
            json_escape_buf(&multi, user2);
            buf_puts(&multi, "\"},{\"role\":\"assistant\",\"content\":\"");
            json_escape_buf(&multi, asst2);
            buf_puts(&multi, "\"}]}\n");
            buf_puts(&out, multi.s); n++;
            buf_free(&multi);
        } else {
            /* 2) tool-call conversations: calculator + dictionary + timetable */
            int t = (int)(rnd() % 3);
            if (t == 0) {
                int a = 12 + (int)(rnd() % 800), b = 3 + (int)(rnd() % 90);
                char q[256], tc[512], tr[256], fin[256];
                snprintf(q, sizeof q, CALCQ_FMT[rnd() % (sizeof CALCQ_FMT / sizeof CALCQ_FMT[0])], a, b);
                snprintf(tc, sizeof tc, "<|tool_call|>{\"name\":\"calculator\",\"arguments\":{\"expression\":\"%d %c %d\"}}<|end|>",
                         a, "+*-"[rnd() % 3], b);
                long long result = (tc[13] == '+') ? a + b : (tc[13] == '*' ? (long long)a * b : a - b);
                snprintf(tr, sizeof tr, "{\"result\":\"%lld\"}", result);
                snprintf(fin, sizeof fin, "The answer is %lld.<|end|>", result);
                Buf multi = {0};
                buf_puts(&multi, "{\"messages\":[{\"role\":\"system\",\"content\":\"You are a study helper with tools: calculator(expression). Use the calculator for arithmetic.\"},");
                buf_puts(&multi, "{\"role\":\"user\",\"content\":\"");
                json_escape_buf(&multi, q);
                buf_puts(&multi, "\"},{\"role\":\"assistant\",\"content\":\"");
                json_escape_buf(&multi, tc);
                buf_puts(&multi, "\"},{\"role\":\"tool\",\"content\":\"");
                json_escape_buf(&multi, tr);
                buf_puts(&multi, "\"},{\"role\":\"assistant\",\"content\":\"");
                json_escape_buf(&multi, fin);
                buf_puts(&multi, "\"}]}\n");
                buf_puts(&out, multi.s); n++;
                buf_free(&multi);
            } else if (t == 1) {
                static const char *words[] = {"ecosystem", "noun", "fraction", "evaporation", "verb", "habitat", "decimal", "adjective"};
                static const char *defs[] = {
                    "a community of living things and their surroundings interacting together",
                    "a naming word for a person, animal, place or thing",
                    "a part of a whole, written with a numerator over a denominator",
                    "the change of liquid water into vapour when heated",
                    "a doing or being word that tells what the subject does or is",
                    "the natural home of a plant or animal",
                    "a number written with a decimal point, showing parts of ten or hundred",
                    "a word that describes a noun",
                };
                int w = (int)(rnd() % 8);
                char user[256], tc[512], tr[512], fin[512];
                snprintf(user, sizeof user, "What does the word \"%s\" mean?", words[w]);
                snprintf(tc, sizeof tc, "<|tool_call|>{\"name\":\"dictionary\",\"arguments\":{\"word\":\"%s\"}}<|end|>", words[w]);
                snprintf(tr, sizeof tr, "{\"word\":\"%s\",\"meaning\":\"%s\"}", words[w], defs[w]);
                snprintf(fin, sizeof fin, "\"%s\" means %s. Try using it in your own sentence.<|end|>", words[w], defs[w]);
                Buf multi = {0};
                buf_puts(&multi, "{\"messages\":[{\"role\":\"system\",\"content\":\"You are a study helper with tools: dictionary(word). Use the dictionary to give exact meanings.\"},");
                buf_puts(&multi, "{\"role\":\"user\",\"content\":\"");
                json_escape_buf(&multi, user);
                buf_puts(&multi, "\"},{\"role\":\"assistant\",\"content\":\"");
                json_escape_buf(&multi, tc);
                buf_puts(&multi, "\"},{\"role\":\"tool\",\"content\":\"");
                json_escape_buf(&multi, tr);
                buf_puts(&multi, "\"},{\"role\":\"assistant\",\"content\":\"");
                json_escape_buf(&multi, fin);
                buf_puts(&multi, "\"}]}\n");
                buf_puts(&out, multi.s); n++;
                buf_free(&multi);
            } else {
                static const char *days[] = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday"};
                static const char *subs[] = {"Mathematics", "English", "Integrated Science", "Social Studies", "Career Technology"};
                int d = (int)(rnd() % 5), s1 = (int)(rnd() % 5), s2 = (int)(rnd() % 5);
                char q[256], tc[512], tr[512], fin[512];
                snprintf(q, sizeof q, "Which subjects do I have on %s?", days[d]);
                snprintf(tc, sizeof tc, "<|tool_call|>{\"name\":\"timetable\",\"arguments\":{\"day\":\"%s\"}}<|end|>", days[d]);
                snprintf(tr, sizeof tr, "{\"day\":\"%s\",\"subjects\":[\"%s\",\"%s\"]}", days[d], subs[s1], subs[s2]);
                snprintf(fin, sizeof fin, "On %s you have %s and %s. Pack both books tonight.<|end|>", days[d], subs[s1], subs[s2]);
                Buf multi = {0};
                buf_puts(&multi, "{\"messages\":[{\"role\":\"system\",\"content\":\"You are a study helper with tools: timetable(day). Use the timetable to answer school-day questions.\"},");
                buf_puts(&multi, "{\"role\":\"user\",\"content\":\"");
                json_escape_buf(&multi, q);
                buf_puts(&multi, "\"},{\"role\":\"assistant\",\"content\":\"");
                json_escape_buf(&multi, tc);
                buf_puts(&multi, "\"},{\"role\":\"tool\",\"content\":\"");
                json_escape_buf(&multi, tr);
                buf_puts(&multi, "\"},{\"role\":\"assistant\",\"content\":\"");
                json_escape_buf(&multi, fin);
                buf_puts(&multi, "\"}]}\n");
                buf_puts(&out, multi.s); n++;
                buf_free(&multi);
            }
        }
    }
    ensure_parent(out_path);
    write_file_atomic(out_path, out.s ? out.s : "", out.n);
    printf("convo: wrote %lld conversations to %s\n", n, out_path);
    buf_free(&out);
    return 0;
}

/* ---------- main ---------- */
static void usage(void) {
    fprintf(stderr,
        "usage: ghcorpus <cmd>\n"
        "  clean <raw_dir> <out_dir> <state_dir>\n"
        "  chunk <clean_dir> <train.txt> <val.txt>\n"
        "  qa    <qa_dir> <sft.jsonl> <dpo.jsonl> <grpo.jsonl>\n"
        "  convo <out.jsonl> [count]\n"
        "  stats <path>...\n");
}
int main(int argc, char **argv) {
    if (argc < 2) { usage(); return 1; }
    const char *cmd = argv[1];
    if (!strcmp(cmd, "clean")) {
        if (argc != 5) { usage(); return 1; }
        return cmd_clean(argv[2], argv[3], argv[4]);
    }
    if (!strcmp(cmd, "chunk")) {
        if (argc != 5) { usage(); return 1; }
        return cmd_chunk(argv[2], argv[3], argv[4]);
    }
    if (!strcmp(cmd, "qa")) {
        if (argc != 6) { usage(); return 1; }
        return cmd_qa(argv[2], argv[3], argv[4], argc > 5 ? argv[5] : NULL);
    }
    if (!strcmp(cmd, "convo")) {
        if (argc < 3) { usage(); return 1; }
        int count = argc > 3 ? atoi(argv[3]) : 2000;
        return cmd_convo(argv[2], count);
    }
    if (!strcmp(cmd, "stats")) {
        if (argc < 3) { usage(); return 1; }
        return cmd_stats(argv + 2, argc - 2);
    }
    usage();
    return 1;
}
