import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Scanner;
// mohammed
// mohammedmostafaf


/**
 * AES-128 (Rijndael, 128-bit block, 128-bit key, 10 rounds).
 *
 * Key Expansion : 16-byte key -> W[0..43] (44 words) -> 11 round keys K0..K10
 * Encryption : AddRoundKey(K0); rounds 1-9: SubBytes, ShiftRows, MixColumns,
 * AddRoundKey;
 * round 10: SubBytes, ShiftRows, AddRoundKey (no MixColumns)
 * Decryption : AddRoundKey(K10); rounds 9..1: InvShiftRows, InvSubBytes,
 * AddRoundKey, InvMixColumns;
 * last: InvShiftRows, InvSubBytes, AddRoundKey(K0)
 *
 * The state is a 4x4 byte matrix filled column by column: state[row][col] =
 * block[4*col + row].
 * Reference: Paar & Pelzl, "Understanding Cryptography", Chapter 4, and
 * FIPS-197.
 */
public class AesCipher {

    // ----------------------------------------------------------------------
    // Tables
    // ----------------------------------------------------------------------

    // S-box: row = high nibble, column = low nibble of the input byte
    static final int[] SBOX = {
            0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
            0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
            0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
            0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
            0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
            0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
            0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
            0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
            0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
            0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
            0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
            0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
            0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
            0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
            0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
            0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16
    };

    // Inverse S-box, built from SBOX (S is bijective, so INV[S[x]] = x)
    static final int[] INV_SBOX = new int[256];
    static {
        for (int i = 0; i < 256; i++)
            INV_SBOX[SBOX[i]] = i;
    }

    // Round constants RC[1..10] (only the leftmost byte of the word is affected)
    static final int[] RCON = { 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36 };

    static final int ROUNDS = 10;

    // ----------------------------------------------------------------------
    // GF(2^8) arithmetic (irreducible polynomial x^8 + x^4 + x^3 + x + 1 = 0x11B)
    // ----------------------------------------------------------------------

    static int xtime(int a) {
        a <<= 1;
        if ((a & 0x100) != 0)
            a ^= 0x11B;
        return a & 0xFF;
    }

    static int mul(int a, int b) {
        int result = 0;
        while (b > 0) {
            if ((b & 1) != 0)
                result ^= a;
            a = xtime(a);
            b >>= 1;
        }
        return result;
    }

    // ----------------------------------------------------------------------
    // Formatting helpers
    // ----------------------------------------------------------------------

    static String hex2(int b) {
        return String.format("%02x", b & 0xFF);
    }

    static String wordHex(int[] w) {
        StringBuilder sb = new StringBuilder();
        for (int b : w)
            sb.append(hex2(b));
        return sb.toString();
    }

    static String bytesHex(byte[] bytes) {
        StringBuilder sb = new StringBuilder();
        for (byte b : bytes)
            sb.append(hex2(b));
        return sb.toString();
    }

    static byte[] hexToBytes(String hex) {
        byte[] out = new byte[hex.length() / 2];
        for (int i = 0; i < out.length; i++) {
            out[i] = (byte) Integer.parseInt(hex.substring(2 * i, 2 * i + 2), 16);
        }
        return out;
    }

    /** Prints several 4x4 matrices side by side, with a title above each one. */
    static void printMatrices(String[] titles, int[][][] mats) {
        StringBuilder head = new StringBuilder("    ");
        for (String t : titles)
            head.append(String.format("%-15s", t));
        System.out.println(head.toString().stripTrailing());
        for (int r = 0; r < 4; r++) {
            StringBuilder line = new StringBuilder("    ");
            for (int[][] m : mats) {
                line.append(String.format("%-15s",
                        hex2(m[r][0]) + " " + hex2(m[r][1]) + " " + hex2(m[r][2]) + " " + hex2(m[r][3])));
            }
            System.out.println(line.toString().stripTrailing());
        }
    }

    // ----------------------------------------------------------------------
    // State conversion
    // ----------------------------------------------------------------------

    /** 16 bytes -> 4x4 state, filled column by column. */
    static int[][] toState(int[] block) {
        int[][] s = new int[4][4];
        for (int c = 0; c < 4; c++)
            for (int r = 0; r < 4; r++)
                s[r][c] = block[4 * c + r];
        return s;
    }

    /** 4x4 state -> 16 bytes, read column by column. */
    static int[] fromState(int[][] s) {
        int[] block = new int[16];
        for (int c = 0; c < 4; c++)
            for (int r = 0; r < 4; r++)
                block[4 * c + r] = s[r][c];
        return block;
    }

    // ----------------------------------------------------------------------
    // PART 1: Key Expansion
    // ----------------------------------------------------------------------

    /**
     * Expands the 16-byte key into 44 words W[0..43] and returns the 11 round keys
     * (each 16 bytes: roundKey[r][4*c + j] = W[4r + c][j]).
     *
     * W[i] = W[i-4] XOR W[i-1] if i is not a multiple of 4
     * W[i] = W[i-4] XOR g(W[i-1]) if i is a multiple of 4
     * g(w) = SubWord(RotWord(w)) with RC[i/4] XORed into the first byte
     */
    static int[][] keyExpansion(byte[] key) {
        int[][] w = new int[44][4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                w[i][j] = key[4 * i + j] & 0xFF;

        System.out.println("K0 = the key itself: W0 W1 W2 W3 (each word is one column of the matrix)");
        System.out.println("K0 = " + wordHex(w[0]) + " " + wordHex(w[1]) + " " + wordHex(w[2]) + " " + wordHex(w[3]));

        for (int i = 4; i < 44; i++) {
            int[] t = w[i - 1].clone();
            boolean first = (i % 4 == 0);

            if (first) {
                int round = i / 4;
                int[] rot = { t[1], t[2], t[3], t[0] }; // RotWord
                int[] sub = { SBOX[rot[0]], SBOX[rot[1]], SBOX[rot[2]], SBOX[rot[3]] }; // SubWord
                int[] g = sub.clone();
                g[0] ^= RCON[round - 1]; // Rcon
                System.out.println();
                System.out.println("Round key K" + round + ":");
                System.out.println("  W" + (i - 1) + " = " + wordHex(t)
                        + " | RotWord = " + wordHex(rot)
                        + " | SubWord = " + wordHex(sub)
                        + " | Rcon = " + hex2(RCON[round - 1])
                        + " -> T = " + wordHex(g));

                t = g;
            }

            for (int j = 0; j < 4; j++)
                w[i][j] = w[i - 4][j] ^ t[j];

            String right = first ? "T" : "W" + (i - 1);
            System.out.println("  W" + i + " = W" + (i - 4) + " xor " + right + " = "
                    + wordHex(w[i - 4]) + " xor " + wordHex(t) + " = " + wordHex(w[i]));
        }

        int[][] roundKeys = new int[ROUNDS + 1][16];
        for (int r = 0; r <= ROUNDS; r++)
            for (int c = 0; c < 4; c++)
                for (int j = 0; j < 4; j++)
                    roundKeys[r][4 * c + j] = w[4 * r + c][j];

        System.out.println();
        System.out.println("Round keys (each = 4 words):");
        for (int r = 0; r <= ROUNDS; r++) {
            System.out.println("  K" + r + (r < 10 ? " " : "") + " = " + wordHex(w[4 * r]) + " " + wordHex(w[4 * r + 1])
                    + " " + wordHex(w[4 * r + 2]) + " " + wordHex(w[4 * r + 3]));
        }
        return roundKeys;
    }

    // ----------------------------------------------------------------------
    // The layers (each returns a NEW state)
    // ----------------------------------------------------------------------

    static int[][] addRoundKey(int[][] s, int[] roundKey) {
        int[][] o = new int[4][4];
        for (int c = 0; c < 4; c++)
            for (int r = 0; r < 4; r++)
                o[r][c] = s[r][c] ^ roundKey[4 * c + r];
        return o;
    }

    static int[][] subBytes(int[][] s) {
        int[][] o = new int[4][4];
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                o[r][c] = SBOX[s[r][c]];
        return o;
    }

    static int[][] invSubBytes(int[][] s) {
        int[][] o = new int[4][4];
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                o[r][c] = INV_SBOX[s[r][c]];
        return o;
    }

    /** Row r is rotated left by r positions. */
    static int[][] shiftRows(int[][] s) {
        int[][] o = new int[4][4];
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                o[r][c] = s[r][(c + r) % 4];
        return o;
    }

    /** Row r is rotated right by r positions. */
    static int[][] invShiftRows(int[][] s) {
        int[][] o = new int[4][4];
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                o[r][(c + r) % 4] = s[r][c];
        return o;
    }

    /**
     * Each column is multiplied by the fixed matrix [02 03 01 01; 01 02 03 01; 01
     * 01 02 03; 03 01 01 02].
     */
    static int[][] mixColumns(int[][] s) {
        int[][] o = new int[4][4];
        for (int c = 0; c < 4; c++) {
            int a0 = s[0][c], a1 = s[1][c], a2 = s[2][c], a3 = s[3][c];
            o[0][c] = mul(2, a0) ^ mul(3, a1) ^ a2 ^ a3;
            o[1][c] = a0 ^ mul(2, a1) ^ mul(3, a2) ^ a3;
            o[2][c] = a0 ^ a1 ^ mul(2, a2) ^ mul(3, a3);
            o[3][c] = mul(3, a0) ^ a1 ^ a2 ^ mul(2, a3);
        }
        return o;
    }

    /**
     * Each column is multiplied by the inverse matrix [0E 0B 0D 09; 09 0E 0B 0D; 0D
     * 09 0E 0B; 0B 0D 09 0E].
     */
    static int[][] invMixColumns(int[][] s) {
        int[][] o = new int[4][4];
        for (int c = 0; c < 4; c++) {
            int a0 = s[0][c], a1 = s[1][c], a2 = s[2][c], a3 = s[3][c];
            o[0][c] = mul(14, a0) ^ mul(11, a1) ^ mul(13, a2) ^ mul(9, a3);
            o[1][c] = mul(9, a0) ^ mul(14, a1) ^ mul(11, a2) ^ mul(13, a3);
            o[2][c] = mul(13, a0) ^ mul(9, a1) ^ mul(14, a2) ^ mul(11, a3);
            o[3][c] = mul(11, a0) ^ mul(13, a1) ^ mul(9, a2) ^ mul(14, a3);
        }
        return o;
    }

    // ----------------------------------------------------------------------
    // PART 2: Encryption / Decryption of one 128-bit block
    // ----------------------------------------------------------------------

    static int[] encryptBlock(int[] block, int[][] rk) {
        int[][] s = toState(block);

        // Round 0: AddRoundKey only
        int[][] after = addRoundKey(s, rk[0]);
        System.out.println("Round 0 (AddRoundKey only):");
        printMatrices(new String[] { "Input", "K0", "Output" },
                new int[][][] { s, toState(rk[0]), after });
        s = after;

        for (int round = 1; round <= ROUNDS; round++) {
            boolean last = (round == ROUNDS);
            int[][] start = s;
            int[][] sub = subBytes(start);
            int[][] shift = shiftRows(sub);
            int[][] mix = last ? shift : mixColumns(shift); // last round: no MixColumns
            int[][] out = addRoundKey(mix, rk[round]);

            System.out.println("Round " + round + (last ? " (final, no MixColumns):" : ":"));
            if (last) {
                printMatrices(new String[] { "Start", "SubBytes", "ShiftRows", "K" + round, "AddRoundKey" },
                        new int[][][] { start, sub, shift, toState(rk[round]), out });
            } else {
                printMatrices(
                        new String[] { "Start", "SubBytes", "ShiftRows", "MixColumns", "K" + round, "AddRoundKey" },
                        new int[][][] { start, sub, shift, mix, toState(rk[round]), out });
            }

            s = out;
        }
        return fromState(s);
    }

    static int[] decryptBlock(int[] block, int[][] rk) {
        int[][] s = toState(block);

        for (int i = ROUNDS; i >= 1; i--) {
            boolean firstInverse = (i == ROUNDS); // inverse of round 10 has no InvMixColumns
            int[][] start = s;
            int[][] key = addRoundKey(start, rk[i]);
            int[][] mix = firstInverse ? key : invMixColumns(key);
            int[][] shift = invShiftRows(mix);
            int[][] sub = invSubBytes(shift);

            System.out.println("Inverse of round " + i + " (uses K" + i
                    + (firstInverse ? ", no InvMixColumns):" : "):"));
            if (firstInverse) {
                printMatrices(new String[] { "Start", "K" + i, "AddRoundKey", "InvShiftRows", "InvSubBytes" },
                        new int[][][] { start, toState(rk[i]), key, shift, sub });
            } else {
                printMatrices(
                        new String[] { "Start", "K" + i, "AddRoundKey", "InvMixColumns", "InvShiftRows",
                                "InvSubBytes" },
                        new int[][][] { start, toState(rk[i]), key, mix, shift, sub });
            }

            s = sub;
        }

        // Round 0: just the key addition with K0
        int[][] out = addRoundKey(s, rk[0]);

        System.out.println("Round 0 (AddRoundKey with K0 only):");
        printMatrices(new String[] { "Start", "K0", "Plaintext" },
                new int[][][] { s, toState(rk[0]), out });

        return fromState(out);
    }

    // ----------------------------------------------------------------------
    // Input handling
    // ----------------------------------------------------------------------

    /** Key: exactly 16 ASCII characters (16 bytes), or exactly 32 hex digits. */
    static byte[] parseKey(String raw) {
        String s = raw.trim();
        if (s.matches("[0-9a-fA-F]{32}"))
            return hexToBytes(s);
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        return bytes.length == 16 ? bytes : null;
    }

    /**
     * PKCS#7 padding: always adds 1..16 bytes so the length is a multiple of 16.
     */
    static byte[] pad(byte[] data) {
        int padLen = 16 - (data.length % 16);
        byte[] out = Arrays.copyOf(data, data.length + padLen);
        for (int i = data.length; i < out.length; i++)
            out[i] = (byte) padLen;
        return out;
    }

    static byte[] unpad(byte[] data) {
        int padLen = data[data.length - 1] & 0xFF;
        if (padLen < 1 || padLen > 16 || padLen > data.length)
            return data;
        return Arrays.copyOf(data, data.length - padLen);
    }

    static int[] toInts(byte[] bytes, int from) {
        int[] out = new int[16];
        for (int i = 0; i < 16; i++)
            out[i] = bytes[from + i] & 0xFF;
        return out;
    }

    // ----------------------------------------------------------------------
    // Main
    // ----------------------------------------------------------------------

    public static void main(String[] args) {
        Scanner in = new Scanner(System.in, StandardCharsets.UTF_8);

        System.out.println("AES-128 Encryption & Decryption");
        System.out.println("-".repeat(31));

        String text;
        while (true) {
            System.out.print("Enter the plain text: ");
            text = in.nextLine();
            if (!text.isEmpty())
                break;
            System.out.println("  Text cannot be empty, try again.");
        }

        byte[] key;
        while (true) {
            System.out.print("Enter the key (16 characters, or 32 hex digits): ");
            key = parseKey(in.nextLine());
            if (key != null)
                break;
            System.out.println("  Invalid key: use exactly 16 characters (16 bytes) or exactly 32 hex digits.");
        }

        // ---- Part 1: Key Expansion ----
        System.out.println("\n" + "=".repeat(70));
        System.out.println("PART 1: KEY EXPANSION");
        System.out.println("=".repeat(70));
        System.out.println("Key (hex): " + bytesHex(key));
        int[][] roundKeys = keyExpansion(key);

        // ---- Part 2: Encryption ----
        byte[] padded = pad(text.getBytes(StandardCharsets.UTF_8));
        int blocks = padded.length / 16;

        System.out.println("\n" + "=".repeat(70));
        System.out.println("PART 2: ENCRYPTION");
        System.out.println("=".repeat(70));
        System.out.println("Plaintext (hex, padded) : " + bytesHex(padded));
        System.out.println("Number of 128-bit blocks: " + blocks);

        byte[] cipher = new byte[padded.length];
        for (int b = 0; b < blocks; b++) {
            System.out.println("\n--- Block " + (b + 1) + " of " + blocks + " ---");
            int[] out = encryptBlock(toInts(padded, b * 16), roundKeys);
            for (int i = 0; i < 16; i++)
                cipher[b * 16 + i] = (byte) out[i];
            System.out.println("Ciphertext block: " + bytesHex(Arrays.copyOfRange(cipher, b * 16, b * 16 + 16)));
        }
        System.out.println("\nCiphertext (hex): " + bytesHex(cipher));

        // ---- Part 3: Decryption ----
        System.out.println("\n" + "=".repeat(70));
        System.out.println("PART 3: DECRYPTION");
        System.out.println("=".repeat(70));

        byte[] plain = new byte[cipher.length];
        for (int b = 0; b < blocks; b++) {
            System.out.println("\n--- Block " + (b + 1) + " of " + blocks + " ---");
            int[] out = decryptBlock(toInts(cipher, b * 16), roundKeys);
            for (int i = 0; i < 16; i++)
                plain[b * 16 + i] = (byte) out[i];
            System.out.println("Plaintext block: " + bytesHex(Arrays.copyOfRange(plain, b * 16, b * 16 + 16)));
        }
        String decrypted = new String(unpad(plain), StandardCharsets.UTF_8);

        System.out.println("\n" + "=".repeat(70));
        System.out.println("Original text  : " + text);
        System.out.println("Decrypted text : " + decrypted);
        System.out.println(decrypted.equals(text) ? "MATCH" : "MISMATCH");

        in.close();
    }
}
