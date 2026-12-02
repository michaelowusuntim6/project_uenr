/* test_ghcorpus.c — sanity checks for the Ghana corpus text pipeline.
 *
 * Builds a tiny raw text with the classic failure patterns (page-number-only
 * lines, repeated headers, ligatures, hyphen line breaks), runs the same
 * cleaning logic indirectly by linking against nothing (ghcorpus is a
 * standalone binary), so this test shells out to the built binary and checks
 * its observable outputs. It also validates the chunker/dedup contract.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define GH "corpus/tools/ghcorpus"

static int fail_count = 0;
#define CHECK(cond, msg) do { \
    if (cond) printf("ok   %s\n", msg); \
    else { printf("FAIL %s\n", msg); fail_count++; } \
} while (0)

static char *slurp(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    size_t cap = 1 << 20, n = 0;
    char *buf = malloc(cap);
    if (!buf) { fclose(f); return NULL; }
    n = fread(buf, 1, cap - 1, f);
    fclose(f);
    buf[n] = 0;
    return buf;
}

int main(void) {
    /* fresh sandbox every run: stale .done markers would skip stages */
    system("rm -rf build/test-corpus && mkdir -p build/test-corpus/raw/x build/test-corpus/out build/test-corpus/state");

    /* raw doc: repeated header on every page, page numbers, ligature,
     * hyphen-broken word, form-feed pages */
    const char *raw =
        "MY BOOK HEADER\n"
        "Page 1\n"
        "The pro\xef\xac\x81t of the method is well docu-\n"
        "mented in many books today.\n"
        "\f"
        "MY BOOK HEADER\n"
        "Page 2\n"
        "Students in Ghana study science every day.\n"
        "\f"
        "MY BOOK HEADER\n"
        "Page 3\n"
        "52\n"
        "Fractions name parts of one whole.\n";
    FILE *f = fopen("build/test-corpus/raw/x/doc.txt", "wb");
    fwrite(raw, 1, strlen(raw), f);
    fclose(f);

    int rc = system(GH " clean build/test-corpus/raw build/test-corpus/out "
                       "build/test-corpus/state >/dev/null 2>&1");
    CHECK(rc == 0, "clean runs successfully");
    char *cleaned = slurp("build/test-corpus/out/x/doc.txt");
    CHECK(cleaned != NULL, "cleaned file exists");
    if (cleaned) {
        CHECK(strstr(cleaned, "MY BOOK HEADER") == NULL, "repeated header removed");
        CHECK(strstr(cleaned, "profit") != NULL, "ligature fi expanded");
        CHECK(strstr(cleaned, "documented") != NULL, "hyphen line-break rejoined");
        CHECK(strstr(cleaned, "Fractions") != NULL, "content preserved");
    }

    /* chunk: two distinct paragraphs in two files; duplicate chunk removed.
     * Paragraphs are padded above the 300-char chunk minimum so each becomes
     * its own chunk line, matching real textbook prose. */
    const char *alpha =
        "Alpha paragraph about ecosystems in Ghana and their plants, with "
        "padding text so the paragraph passes the three hundred character "
        "chunk minimum of the builder and is emitted as its own line. Learners who practise this idea every week remember it far longer, and teachers in Ghana use the same approach in the classroom.";
    const char *beta =
        "Beta paragraph about the water cycle and rainfall patterns in the "
        "forest zones of southern Ghana, again with padding text so it is "
        "emitted as its own chunk line by the builder. Learners who practise this idea every week remember it far longer, and teachers in Ghana use the same approach in the classroom.";
    const char *gamma =
        "Gamma paragraph about multiplication tables and daily practice in "
        "the mathematics classroom, padded so the builder emits it as its "
        "own chunk line during the chunking stage. Learners who practise this idea every week remember it far longer, and teachers in Ghana use the same approach in the classroom.";
    /* delta = beta with one word swapped -> MinHash near-dup of beta */
    const char *beta_nd = strstr(beta, " rainfall patterns");
    char delta[1024];
    snprintf(delta, sizeof delta, "%.*s rainstorm patterns%s",
             (int)(beta_nd - beta), beta, beta_nd + strlen(" rainfall patterns"));
    /* epsilon = boilerplate-heavy: 10-word spans reused from alpha + beta */
    char epsilon[1024];
    const char *a20 = alpha, *b20 = beta;
    snprintf(epsilon, sizeof epsilon, "%.130s %.130s", a20, b20);
    f = fopen("build/test-corpus/out/x/doc.txt", "wb");
    fprintf(f, "%s\n\n%s\n\n%s\n\n%s\n\n%s\n", alpha, alpha, beta, delta, epsilon);
    fclose(f);
    f = fopen("build/test-corpus/out/x/other.txt", "wb");
    fprintf(f, "%s\n", gamma);
    fclose(f);
    rc = system(GH " chunk build/test-corpus/out build/test-corpus/train.txt "
                     "build/test-corpus/val.txt >/dev/null 2>&1");
    CHECK(rc == 0, "chunk runs successfully");
    char *train = slurp("build/test-corpus/train.txt");
    char *val = slurp("build/test-corpus/val.txt");
    CHECK(train && val, "train/val written");
    if (train && val) {
        /* holdout is per document: content may land in val */
        const char *both = strstr(train, "Beta paragraph")
                               ? train : (strstr(val, "Beta paragraph") ? val : NULL);
        CHECK(both != NULL, "chunk content present");
        CHECK(strstr(train, "Gamma") != NULL || strstr(val, "Gamma") != NULL,
              "other file chunked");
        int alpha_count = 0;
        for (const char *p = strstr(train, "Alpha"); p; p = strstr(p + 1, "Alpha"))
            alpha_count++;
        CHECK(alpha_count <= 1, "duplicate chunk removed");
        CHECK(strstr(train, "rainstorm patterns") == NULL &&
              strstr(val, "rainstorm patterns") == NULL,
              "near-duplicate chunk removed");
        CHECK(strstr(train, epsilon) == NULL && strstr(val, epsilon) == NULL,
              "boilerplate-heavy chunk removed");
    }
    if (val) CHECK(strstr(val, "Alpha") == NULL || strstr(train, "Alpha") == NULL,
                   "doc holdout keeps chunks in one side");

    /* qa: minimal BECE section with answer key */
    mkdir("build/test-corpus/qa", 0755);
    f = fopen("build/test-corpus/qa/x.txt", "wb");
    fprintf(f,
        "BECE 2019- INTEGRATED SCIENCE- OBJECTIVE TEST QUESTIONS WITH ANSWERS\n"
        "1. The brain of the computer is the\n"
        "A. monitor\n"
        "B. central processing unit\n"
        "C. keyboard\n"
        "D. printer\n"
        "2. Water changes to vapour during\n"
        "A. freezing\n"
        "B. melting\n"
        "C. evaporation\n"
        "D. condensation\n"
        "1. B. central processing unit\n"
        "2. C. evaporation\n");
    fclose(f);
    rc = system(GH " qa build/test-corpus/qa build/test-corpus/s.jsonl "
                   "build/test-corpus/d.jsonl build/test-corpus/g.jsonl >/dev/null 2>&1");
    CHECK(rc == 0, "qa runs successfully");
    char *sft = slurp("build/test-corpus/s.jsonl");
    char *dpo = slurp("build/test-corpus/d.jsonl");
    CHECK(sft && strstr(sft, "\"messages\"") && strstr(sft, "central processing unit"),
          "sft message with correct answer");
    CHECK(dpo && strstr(dpo, "\"chosen\":\"central processing unit\"") &&
                strstr(dpo, "\"rejected\""), "dpo pair with examiner distractor");
    if (sft && strstr(sft, "\"messages\"") && strstr(sft, "evaporation"))
        CHECK(strstr(sft, "C: evaporation") != NULL, "second question answered");

    /* keep artifacts for debugging: system("rm -rf build/test-corpus"); */
    printf(fail_count ? "\nFAILURES: %d\n" : "\nall ghcorpus checks passed\n", fail_count);
    return fail_count ? 1 : 0;
}
