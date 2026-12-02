/* Fixture generator using the unmodified portable integer kernels from
 * https://github.com/corsix/amx at 483714bb051da088d08a66724b22dd08a5db3c99.
 * Supply emulate.h, mac16.c, vecint.c, matint.c and genlut.c from that checkout
 * to the compiler. The upstream MIT notice is in src/apple/LICENSE-MIT-amx.
 * No comparison with architectura is performed by this generator.
 */
#include "emulate.h"
#include <stdio.h>
#include <inttypes.h>

uint32_t AMX_VER;
float bf16_to_f32(uint32_t x) { x <<= 16; float out; memcpy(&out, &x, 4); return out; }
void emulate_AMX_MAC16(amx_state*, uint64_t);
void emulate_AMX_VECINT(amx_state*, uint64_t);
void emulate_AMX_MATINT(amx_state*, uint64_t);
void emulate_AMX_GENLUT(amx_state*, uint64_t);

static void emit(unsigned op, unsigned seed, uint64_t operand) {
    amx_state state;
    unsigned char* bytes = (unsigned char*)&state;
    for (size_t i = 0; i < sizeof(state); ++i) bytes[i] = (unsigned char)(i * 37 + (i >> 5) * 11 + seed);
    switch (op) {
    case 14: emulate_AMX_MAC16(&state, operand); break;
    case 18: emulate_AMX_VECINT(&state, operand); break;
    case 20: emulate_AMX_MATINT(&state, operand); break;
    case 22: emulate_AMX_GENLUT(&state, operand); break;
    }
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    for (size_t i = 0; i < sizeof(state); ++i) hash = (hash ^ bytes[i]) * UINT64_C(0x100000001b3);
    printf("%u,%u,%u,%016" PRIx64 ",%016" PRIx64 "\n", AMX_VER, op, seed, operand, hash);
}
int main(void) {
    static const unsigned types[] = {0,3,4,9,10,11,12,13};
    puts("# generation,opcode,seed,operand,FNV64_of_complete_X_Y_Z_image");
    for (AMX_VER = 1; AMX_VER <= 4; ++AMX_VER) {
        for (unsigned seed = 0; seed < 64; ++seed) {
            uint64_t xy = ((uint64_t)((seed*13)&511) << 10) | ((seed*7)&511);
            uint64_t row = (uint64_t)((seed*3)&63) << 20;
            uint64_t mac = xy | row | ((uint64_t)(seed%8) << 27) | ((uint64_t)(seed%3) << 41)
                | ((uint64_t)((seed>>2)%3) << 32) | ((uint64_t)(seed%8) << 55)
                | ((uint64_t)(seed&15) << 60);
            emit(14,seed,mac);
            uint64_t integer = xy | row | ((uint64_t)types[seed%8] << 42)
                | ((uint64_t)(seed%13) << 47) | ((uint64_t)(seed%16) << 58)
                | ((uint64_t)(seed&1) << 63) | ((uint64_t)((seed>>1)&1) << 26)
                | ((uint64_t)((seed>>2)&1) << 29) | ((uint64_t)((seed>>3)&1) << 30)
                | ((uint64_t)(seed%8) << 32) | ((uint64_t)((seed>>4)&1) << 31);
            emit(18,seed,integer);
            integer &= ~(UINT64_C(63) << 47);
            integer |= (uint64_t)(seed%10) << 47;
            emit(20,seed,integer);
            uint64_t lut = (seed*7)&511;
            lut |= (uint64_t)(3+seed%13) << 53;
            lut |= (uint64_t)(seed%8) << 60;
            lut |= (uint64_t)((seed>>1)&1) << 59;
            lut |= (uint64_t)((seed>>2)&1) << 10;
            lut |= (uint64_t)((seed>>3)&1) << 25;
            lut |= (uint64_t)((seed>>4)&1) << 26;
            lut |= row;
            emit(22,seed,lut);
        }
    }
    return 0;
}
