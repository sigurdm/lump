#include <stdio.h>
#include <gmp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0xabcdef0123456789ULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void print_z(const char *tag, mpz_srcptr x) {
    char *s = mpz_get_str(NULL, 16, x);
    printf("%s:%s\n", tag, s);
    free(s);
}

int main(void) {
    mpz_t a, b;
    mpz_inits(a, b, NULL);

    void (*free_fn)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &free_fn);

    /* 1. import / export across orders, endians, word sizes, nails */
    uint8_t src_bytes[64];
    for (int i = 0; i < 64; i++) src_bytes[i] = (uint8_t)next_u64();

    /* op == 0 export with rop == NULL */
    mpz_set_ui(a, 0);
    size_t zcnt = 999;
    void *zp = mpz_export(NULL, &zcnt, 1, 4, 1, 0, a);
    printf("exp0:ptr_null=%d:cnt=%zu\n", zp == NULL, zcnt);

    const int orders[] = {-1, 1};
    const int endians[] = {-1, 0, 1};
    const size_t sizes[] = {1, 2, 3, 4, 8};
    const size_t nails[] = {0, 2, 4, 7};

    for (size_t oi = 0; oi < 2; oi++) {
        for (size_t ei = 0; ei < 3; ei++) {
            for (size_t si = 0; si < 5; si++) {
                size_t sz = sizes[si];
                size_t nl = nails[(oi + ei + si) % 4];
                if (nl >= 8 * sz) nl = 0;
                size_t cnt_in = 7;

                mpz_import(a, cnt_in, orders[oi], sz, endians[ei], nl, src_bytes);
                print_z("imp", a);

                size_t cnt_out = 0;
                uint8_t *out = mpz_export(NULL, &cnt_out, orders[oi], sz, endians[ei], nl, a);
                printf("exp_cnt=%zu:", cnt_out);
                for (size_t k = 0; k < cnt_out * sz; k++) printf("%02x", out[k]);
                putchar('\n');

                mpz_import(b, cnt_out, orders[oi], sz, endians[ei], nl, out);
                if (mpz_cmp(a, b) != 0) {
                    printf("MISMATCH import/export roundtrip\n");
                    return 1;
                }
                if (out != NULL) free_fn(out, cnt_out * sz);
            }
        }
    }

    /* 2. out_str / inp_str via tmpfile() */
    {
        FILE *fp = tmpfile();
        if (!fp) return 1;
        const char *inputs[] = {
            "0", "-1234567890123456789012345", "  -0x1a2b3c!rest", "   0b101101z", "  +99"
        };
        const int bases[] = {10, 10, 0, 0, 10};
        for (int i = 0; i < 5; i++) {
            fputs(inputs[i], fp);
            fputc('\n', fp);
        }
        rewind(fp);
        for (int i = 0; i < 5; i++) {
            mpz_set_ui(a, 777);
            size_t nread = mpz_inp_str(a, fp, bases[i]);
            int nextc = fgetc(fp);
            printf("inp[%d]:nread=%zu:next=%d ", i, nread, nread > 0 ? nextc : -1);
            print_z("val", a);
            /* Drain until newline */
            while (nextc != '\n' && nextc != EOF) nextc = fgetc(fp);
        }
        fclose(fp);

        /* Stream progression on invalid tokens and bare base prefixes */
        const char *stream_cases[] = {
            "blah", "  blah", "-blah", "123abc", "0xzz", "-0xzz", "0b22", "0z", "0x"
        };
        const int stream_bases[] = {10, 10, 10, 10, 0, 0, 0, 0, 0};
        for (size_t ci = 0; ci < sizeof(stream_cases) / sizeof(stream_cases[0]); ci++) {
            fp = tmpfile();
            if (!fp) return 1;
            fputs(stream_cases[ci], fp);
            rewind(fp);
            int reads = 0;
            while (!feof(fp) && reads < 16) {
                mpz_set_ui(a, 555);
                size_t nr = mpz_inp_str(a, fp, stream_bases[ci]);
                printf("inploop[%zu.%d]:nr=%zu:pos=%ld:eof=%d ", ci, reads, nr, ftell(fp), feof(fp) != 0);
                print_z("v", a);
                reads++;
            }
            printf("inploop[%zu]:total=%d\n", ci, reads);
            fclose(fp);
        }

        fp = tmpfile();
        mpz_set_str(a, "-deadbeefcafebabe1234567890", 16);
        size_t w1 = mpz_out_str(fp, -16, a);
        fputc('\n', fp);
        size_t w2 = mpz_out_str(fp, 62, a);
        fputc('\n', fp);
        rewind(fp);
        printf("out_str:w1=%zu:w2=%zu\n", w1, w2);
        char line[256];
        while (fgets(line, sizeof(line), fp)) printf("str_line:%s", line);
        fclose(fp);
    }

    /* 3. out_raw / inp_raw byte-for-byte wire verification */
    {
        const char *raw_strs[] = {
            "0", "1", "-1", "127", "128", "-128", "255", "256", "-256",
            "1234567890123456789012345678901234567890",
            "-9876543210987654321098765432109876543210"
        };
        FILE *fp = tmpfile();
        if (!fp) return 1;
        for (size_t i = 0; i < sizeof(raw_strs) / sizeof(raw_strs[0]); i++) {
            mpz_set_str(a, raw_strs[i], 10);
            long pos_before = ftell(fp);
            size_t nw = mpz_out_raw(fp, a);
            long pos_after = ftell(fp);
            printf("raw_w[%zu]=%zu:%ld\n", i, nw, pos_after - pos_before);
        }
        rewind(fp);
        int byte;
        printf("raw_bytes:");
        while ((byte = fgetc(fp)) != EOF) printf("%02x", byte);
        putchar('\n');

        rewind(fp);
        for (size_t i = 0; i < sizeof(raw_strs) / sizeof(raw_strs[0]); i++) {
            mpz_set_str(b, raw_strs[i], 10);
            size_t nr = mpz_inp_raw(a, fp);
            printf("raw_r[%zu]=%zu:eq=%d\n", i, nr, mpz_cmp(a, b) == 0);
        }
        fclose(fp);
    }

    mpz_clears(a, b, NULL);
    return 0;
}
