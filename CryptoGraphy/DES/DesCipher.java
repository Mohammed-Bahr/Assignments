import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Scanner;

public class DesCipher {

    // ----------------------------------------------------------------------
    // Tables
    // ----------------------------------------------------------------------
    static final int[] IP = {
            58, 50, 42, 34, 26, 18, 10, 2,
            60, 52, 44, 36, 28, 20, 12, 4,
            62, 54, 46, 38, 30, 22, 14, 6,
            64, 56, 48, 40, 32, 24, 16, 8,
            57, 49, 41, 33, 25, 17, 9, 1,
            59, 51, 43, 35, 27, 19, 11, 3,
            61, 53, 45, 37, 29, 21, 13, 5,
            63, 55, 47, 39, 31, 23, 15, 7
    };

    static final int[] IP_INV = {
            40, 8, 48, 16, 56, 24, 64, 32,
            39, 7, 47, 15, 55, 23, 63, 31,
            38, 6, 46, 14, 54, 22, 62, 30,
            37, 5, 45, 13, 53, 21, 61, 29,
            36, 4, 44, 12, 52, 20, 60, 28,
            35, 3, 43, 11, 51, 19, 59, 27,
            34, 2, 42, 10, 50, 18, 58, 26,
            33, 1, 41, 9, 49, 17, 57, 25
    };

    static final int[] E = {
            32, 1, 2, 3, 4, 5,
            4, 5, 6, 7, 8, 9,
            8, 9, 10, 11, 12, 13,
            12, 13, 14, 15, 16, 17,
            16, 17, 18, 19, 20, 21,
            20, 21, 22, 23, 24, 25,
            24, 25, 26, 27, 28, 29,
            28, 29, 30, 31, 32, 1
    };

    static final int[] P = {
            16, 7, 20, 21, 29, 12, 28, 17,
            1, 15, 23, 26, 5, 18, 31, 10,
            2, 8, 24, 14, 32, 27, 3, 9,
            19, 13, 30, 6, 22, 11, 4, 25
    };

    static final int[] PC1 = {
            57, 49, 41, 33, 25, 17, 9, 1,
            58, 50, 42, 34, 26, 18, 10, 2,
            59, 51, 43, 35, 27, 19, 11, 3,
            60, 52, 44, 36, 63, 55, 47, 39,
            31, 23, 15, 7, 62, 54, 46, 38,
            30, 22, 14, 6, 61, 53, 45, 37,
            29, 21, 13, 5, 28, 20, 12, 4
    };

    static final int[] PC2 = {
            14, 17, 11, 24, 1, 5, 3, 28,
            15, 6, 21, 10, 23, 19, 12, 4,
            26, 8, 16, 7, 27, 20, 13, 2,
            41, 52, 31, 37, 47, 55, 30, 40,
            51, 45, 33, 48, 44, 49, 39, 56,
            34, 53, 46, 42, 50, 36, 29, 32
    };

    // Left rotation per round: 1 bit in rounds 1, 2, 9, 16; 2 bits otherwise (total = 28)
    static final int[] SHIFTS = { 1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1 };

    // Right rotation per round: 1 bit in rounds 2, 9, 16; 2 bits otherwise (total = 28)
    static final int[] REVERSE_SHIFTS = { 0, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1 };

    // S-boxes: SBOX[box][row][column]
    static final int[][][] SBOX = {
            { // S1
                    { 14, 4, 13, 1, 2, 15, 11, 8, 3, 10, 6, 12, 5, 9, 0, 7 },
                    { 0, 15, 7, 4, 14, 2, 13, 1, 10, 6, 12, 11, 9, 5, 3, 8 },
                    { 4, 1, 14, 8, 13, 6, 2, 11, 15, 12, 9, 7, 3, 10, 5, 0 },
                    { 15, 12, 8, 2, 4, 9, 1, 7, 5, 11, 3, 14, 10, 0, 6, 13 }
            },
            { // S2
                    { 15, 1, 8, 14, 6, 11, 3, 4, 9, 7, 2, 13, 12, 0, 5, 10 },
                    { 3, 13, 4, 7, 15, 2, 8, 14, 12, 0, 1, 10, 6, 9, 11, 5 },
                    { 0, 14, 7, 11, 10, 4, 13, 1, 5, 8, 12, 6, 9, 3, 2, 15 },
                    { 13, 8, 10, 1, 3, 15, 4, 2, 11, 6, 7, 12, 0, 5, 14, 9 }
            },
            { // S3
                    { 10, 0, 9, 14, 6, 3, 15, 5, 1, 13, 12, 7, 11, 4, 2, 8 },
                    { 13, 7, 0, 9, 3, 4, 6, 10, 2, 8, 5, 14, 12, 11, 15, 1 },
                    { 13, 6, 4, 9, 8, 15, 3, 0, 11, 1, 2, 12, 5, 10, 14, 7 },
                    { 1, 10, 13, 0, 6, 9, 8, 7, 4, 15, 14, 3, 11, 5, 2, 12 }
            },
            { // S4
                    { 7, 13, 14, 3, 0, 6, 9, 10, 1, 2, 8, 5, 11, 12, 4, 15 },
                    { 13, 8, 11, 5, 6, 15, 0, 3, 4, 7, 2, 12, 1, 10, 14, 9 },
                    { 10, 6, 9, 0, 12, 11, 7, 13, 15, 1, 3, 14, 5, 2, 8, 4 },
                    { 3, 15, 0, 6, 10, 1, 13, 8, 9, 4, 5, 11, 12, 7, 2, 14 }
            },
            { // S5
                    { 2, 12, 4, 1, 7, 10, 11, 6, 8, 5, 3, 15, 13, 0, 14, 9 },
                    { 14, 11, 2, 12, 4, 7, 13, 1, 5, 0, 15, 10, 3, 9, 8, 6 },
                    { 4, 2, 1, 11, 10, 13, 7, 8, 15, 9, 12, 5, 6, 3, 0, 14 },
                    { 11, 8, 12, 7, 1, 14, 2, 13, 6, 15, 0, 9, 10, 4, 5, 3 }
            },
            { // S6
                    { 12, 1, 10, 15, 9, 2, 6, 8, 0, 13, 3, 4, 14, 7, 5, 11 },
                    { 10, 15, 4, 2, 7, 12, 9, 5, 6, 1, 13, 14, 0, 11, 3, 8 },
                    { 9, 14, 15, 5, 2, 8, 12, 3, 7, 0, 4, 10, 1, 13, 11, 6 },
                    { 4, 3, 2, 12, 9, 5, 15, 10, 11, 14, 1, 7, 6, 0, 8, 13 }
            },
            { // S7
                    { 4, 11, 2, 14, 15, 0, 8, 13, 3, 12, 9, 7, 5, 10, 6, 1 },
                    { 13, 0, 11, 7, 4, 9, 1, 10, 14, 3, 5, 12, 2, 15, 8, 6 },
                    { 1, 4, 11, 13, 12, 3, 7, 14, 10, 15, 6, 8, 0, 5, 9, 2 },
                    { 6, 11, 13, 8, 1, 4, 10, 7, 9, 5, 0, 15, 14, 2, 3, 12 }
            },
            { // S8
                    { 13, 2, 8, 4, 6, 15, 11, 1, 10, 9, 3, 14, 5, 0, 12, 7 },
                    { 1, 15, 13, 8, 10, 3, 7, 4, 12, 5, 6, 11, 0, 14, 9, 2 },
                    { 7, 11, 4, 1, 9, 12, 14, 2, 0, 6, 10, 13, 15, 3, 5, 8 },
                    { 2, 1, 14, 7, 4, 10, 8, 13, 15, 12, 9, 0, 3, 5, 6, 11 }
            }
    };

    // ----------------------------------------------------------------------
    // Bit helpers
    // ----------------------------------------------------------------------

    /** Output bit i = input bit table[i] (tables are 1-indexed). */
    static int[] permute(int[] in, int[] table) {
        int[] out = new int[table.length];
        for (int i = 0; i < table.length; i++) {
            out[i] = in[table[i] - 1];
        }
        return out;
    }

    static int[] xor(int[] a, int[] b) {
        int[] out = new int[a.length];
        for (int i = 0; i < a.length; i++)
            out[i] = a[i] ^ b[i];
        return out;
    }

    static int[] rotateLeft(int[] in, int n) {
        int[] out = new int[in.length];
        for (int i = 0; i < in.length; i++) {
            out[i] = in[(i + n) % in.length];
        }
        return out;
    }

    static int[] rotateRight(int[] bits, int n) {
        int len = bits.length;
        n %= len;

        int[] out = new int[len];

        System.arraycopy(bits, len - n, out, 0, n);
        System.arraycopy(bits, 0, out, n, len - n);

        return out;
    }

    static int[] concat(int[] a, int[] b) {
        int[] out = new int[a.length + b.length];
        System.arraycopy(a, 0, out, 0, a.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }

    /** bytes -> bits (8 bits per byte, MSB first). */
    static int[] bytesToBits(byte[] bytes) {
        int[] bits = new int[bytes.length * 8];
        for (int i = 0; i < bytes.length; i++) {
            for (int b = 0; b < 8; b++) {
                bits[i * 8 + b] = (bytes[i] >> (7 - b)) & 1;
            }
        }
        return bits;
    }

    /** bits -> bytes (8 bits per byte, MSB first). */
    static byte[] bitsToBytes(int[] bits) {
        byte[] bytes = new byte[bits.length / 8];
        for (int i = 0; i < bytes.length; i++) {
            int v = 0;
            for (int b = 0; b < 8; b++)
                v = (v << 1) | bits[i * 8 + b];
            bytes[i] = (byte) v;
        }
        return bytes;
    }

    /** bits -> binary text, grouped (e.g. group = 4 -> "0001 0010"). */
    static String bin(int[] bits, int group) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < bits.length; i++) {
            if (i > 0 && i % group == 0)
                sb.append(' ');
            sb.append(bits[i]);
        }
        return sb.toString();
    }

    /** bits (length multiple of 4) -> hex text. */
    static String hex(int[] bits) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < bits.length; i += 4) {
            int v = (bits[i] << 3) | (bits[i + 1] << 2) | (bits[i + 2] << 1) | bits[i + 3];
            sb.append(Integer.toHexString(v).toUpperCase());
        }
        return sb.toString();
    }

    static String bytesToHex(byte[] bytes) {
        StringBuilder sb = new StringBuilder();
        for (byte b : bytes)
            sb.append(String.format("%02X", b & 0xFF));
        return sb.toString();
    }

    static byte[] hexToBytes(String hex) {
        byte[] out = new byte[hex.length() / 2];
        for (int i = 0; i < out.length; i++) {
            out[i] = (byte) Integer.parseInt(hex.substring(2 * i, 2 * i + 2), 16);
        }
        return out;
    }

    // ----------------------------------------------------------------------
    // PART 1: Key Scheduling
    // ----------------------------------------------------------------------

    /**
     * Generates the 16 round keys K1..K16 (48 bits each) from the 64-bit key.
     * 64-bit key -> PC-1 (drops the 8 parity bits) -> C0 | D0 (28 bits each)
     * for each round i: C_i = LS(C_(i-1)), D_i = LS(D_(i-1)), K_i = PC-2(C_i | D_i)
     */
    static int[][] keySchedule(int[] key64) {
        int[] key56 = permute(key64, PC1);
        int[] c = Arrays.copyOfRange(key56, 0, 28);
        int[] d = Arrays.copyOfRange(key56, 28, 56);
        int[][] roundKeys = new int[16][];

        System.out.println("Key (64 bit)  : " + bin(key64, 8));
        System.out.println("PC-1 (56 bit) : " + bin(key56, 7));
        System.out.println("C0            : " + bin(c, 7));
        System.out.println("D0            : " + bin(d, 7));
        System.out.println();
        System.out.printf("%-5s %-5s %-31s %-31s %s%n", "Round", "Shift", "C_i (28 bit)", "D_i (28 bit)",
                "K_i = PC-2(C_i D_i) (48 bit)");
        System.out.println("-".repeat(125));

        for (int i = 0; i < 16; i++) {
            c = rotateLeft(c, SHIFTS[i]);
            d = rotateLeft(d, SHIFTS[i]);
            roundKeys[i] = permute(concat(c, d), PC2);

            System.out.printf("%-5d %-5d %-31s %-31s %s  (hex %s)%n", i + 1, SHIFTS[i],
                    bin(c, 7), bin(d, 7), bin(roundKeys[i], 6), hex(roundKeys[i]));
        }
        return roundKeys;
    }

    static int[][] decryptionKeySchedule(int[] key64) {

        // Step 1: Apply PC-1
        int[] key56 = permute(key64, PC1);

        // Step 2: Split into C0 and D0
        int[] c = Arrays.copyOfRange(key56, 0, 28);
        int[] d = Arrays.copyOfRange(key56, 28, 56);

        int[][] decKeys = new int[16][];

        System.out.println("\nDECRYPTION KEY SCHEDULING");
        System.out.println("-".repeat(60));
        System.out.println("Starting from C16 = C0 and D16 = D0");

        for (int i = 0; i < 16; i++) {

            // Step 3: Reverse the rotations
            c = rotateRight(c, REVERSE_SHIFTS[i]);
            d = rotateRight(d, REVERSE_SHIFTS[i]);

            // Step 4: Apply PC-2
            decKeys[i] = permute(concat(c, d), PC2);

            System.out.printf(
                    "Round %-2d Right Shift: %-2d  Key: K%-2d = %s%n",
                    i + 1,
                    REVERSE_SHIFTS[i],
                    16 - i,
                    hex(decKeys[i]));
        }

        return decKeys;
    }

    // ----------------------------------------------------------------------
    // PART 2: Encryption Process
    // ----------------------------------------------------------------------

    /**
     * The f-function: E (32 -> 48), XOR with round key, 8 S-boxes (6 -> 4 bits
     * each), P.
     * S-box lookup: row = first bit and last bit of the 6 bits, column = the 4
     * middle bits.
     */
    static int[] f(int[] r, int[] k) {
        int[] expanded = permute(r, E);
        int[] x = xor(expanded, k);
        int[] sOut = new int[32];

        System.out.println("        E(R)        = " + bin(expanded, 6));
        System.out.println("        E(R) xor K  = " + bin(x, 6));

        for (int i = 0; i < 8; i++) {
            int b0 = x[6 * i], b1 = x[6 * i + 1], b2 = x[6 * i + 2];
            int b3 = x[6 * i + 3], b4 = x[6 * i + 4], b5 = x[6 * i + 5];
            int row = (b0 << 1) | b5;
            int col = (b1 << 3) | (b2 << 2) | (b3 << 1) | b4;
            int val = SBOX[i][row][col];
            for (int b = 0; b < 4; b++) {
                sOut[4 * i + b] = (val >> (3 - b)) & 1;
            }
            System.out.printf("        S%d: in=%d%d%d%d%d%d  row=%d col=%-2d -> %2d (%s)%n", i + 1,
                    b0, b1, b2, b3, b4, b5, row, col, val, bin(Arrays.copyOfRange(sOut, 4 * i, 4 * i + 4), 4));
        }
        int[] out = permute(sOut, P);
        System.out.println("        S-box out   = " + bin(sOut, 4));
        System.out.println("        P(S-box out)= " + bin(out, 4));
        return out;
    }

    /**
     * Processes one 64-bit block with the given 16 round keys (K1..K16 for
     * encryption,
     * K16..K1 for decryption - the structure is the same, only the key order
     * changes).
     */
    static int[] processBlock(int[] block, int[][] roundKeys) {
        int[] afterIp = permute(block, IP);
        int[] l = Arrays.copyOfRange(afterIp, 0, 32);
        int[] r = Arrays.copyOfRange(afterIp, 32, 64);

        System.out.println("Input block      : " + bin(block, 8) + "  (hex " + hex(block) + ")");
        System.out.println("After IP         : " + bin(afterIp, 8));
        System.out.printf("%-6s %-8s %-8s%n", "Round", "L_i", "R_i");
        System.out.println("-".repeat(30));
        System.out.printf("%-6s %-8s %-8s%n", "0", hex(l), hex(r));

        for (int i = 0; i < 16; i++) {
            // detailed f-function view only for round 1 (to keep the output readable)
            int[] fOut = f(r, roundKeys[i]);
            int[] newR = xor(l, fOut); // R_i = L_(i-1) XOR f(R_(i-1), K_i)
            l = r; // L_i = R_(i-1)
            r = newR;
            
            System.out.printf("%-6d %-8s %-8s   (K%d = %s)%n", i + 1, hex(l), hex(r), i + 1, hex(roundKeys[i]));
        }

        int[] preOutput = concat(r, l); // swap L16 / R16
        int[] result = permute(preOutput, IP_INV);

        System.out.println("After swap R16|L16: " + bin(preOutput, 8));
        System.out.println("After IP^-1      : " + bin(result, 8) + "  (hex " + hex(result) + ")");

        return result;
    }

    // ----------------------------------------------------------------------
    // Input handling
    // ----------------------------------------------------------------------

    /** Key: exactly 8 ASCII characters, or exactly 16 hex digits. */
    static byte[] parseKey(String raw) {
        String s = raw.trim();
        if (s.matches("[0-9a-fA-F]{16}")) {
            return hexToBytes(s);
        }
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        if (bytes.length == 8) {
            return bytes;
        }
        return null;
    }

    /** PKCS#5 padding: always adds 1..8 bytes so the length is a multiple of 8. */
    static byte[] pad(byte[] data) {
        int padLen = 8 - (data.length % 8);
        byte[] out = Arrays.copyOf(data, data.length + padLen);
        for (int i = data.length; i < out.length; i++)
            out[i] = (byte) padLen;
        return out;
    }

    static byte[] unpad(byte[] data) {
        int padLen = data[data.length - 1] & 0xFF;
        if (padLen < 1 || padLen > 8 || padLen > data.length)
            return data;
        return Arrays.copyOf(data, data.length - padLen);
    }

    // ----------------------------------------------------------------------
    // Main
    // ----------------------------------------------------------------------

    public static void main(String[] args) {
        Scanner in = new Scanner(System.in, StandardCharsets.UTF_8);

        System.out.println("DES Encryption & Key Scheduling");
        System.out.println("-".repeat(31));

        String text;
        while (true) {
            System.out.print("Enter the text: ");
            text = in.nextLine();
            if (!text.isEmpty())
                break;
            System.out.println("  Text cannot be empty, try again.");
        }

        byte[] keyBytes;
        while (true) {
            System.out.print("Enter the key (8 characters, or 16 hex digits): ");
            keyBytes = parseKey(in.nextLine());
            if (keyBytes != null)
                break;
            System.out.println("  Invalid key: use exactly 8 characters (8 bytes) or exactly 16 hex digits.");
        }

        int[] keyBits = bytesToBits(keyBytes);

        // ---- Part 1: Key Scheduling ----
        System.out.println("\n" + "=".repeat(60));
        System.out.println("PART 1: KEY SCHEDULING");
        System.out.println("=".repeat(60));
        int[][] roundKeys = keySchedule(keyBits);

        // ---- Part 2: Encryption ----
        byte[] padded = pad(text.getBytes(StandardCharsets.UTF_8));
        int blocks = padded.length / 8;

        System.out.println("\n" + "=".repeat(60));
        System.out.println("PART 2: ENCRYPTION PROCESS");
        System.out.println("=".repeat(60));
        System.out.println("Plaintext (hex, padded) : " + bytesToHex(padded));
        System.out.println("Number of 64-bit blocks : " + blocks);

        byte[] cipher = new byte[padded.length];
        for (int b = 0; b < blocks; b++) {
            System.out.println("\n--- Block " + (b + 1) + " of " + blocks + " ---");
            int[] blockBits = bytesToBits(Arrays.copyOfRange(padded, b * 8, b * 8 + 8));
            int[] encrypted = processBlock(blockBits, roundKeys);
            System.arraycopy(bitsToBytes(encrypted), 0, cipher, b * 8, 8);
        }

        System.out.println("\nCiphertext (hex)    : " + bytesToHex(cipher));
        System.out.println("Ciphertext (binary) : " + bin(bytesToBits(cipher), 8));

        // ---- Check: decrypt (same structure, round keys in reverse order K16..K1)
        // ----
        int[][] decKeys = decryptionKeySchedule(keyBits);
        byte[] plain = new byte[cipher.length];
        for (int b = 0; b < blocks; b++) {
            int[] blockBits = bytesToBits(Arrays.copyOfRange(cipher, b * 8, b * 8 + 8));
            int[] decrypted = processBlock(blockBits, decKeys);
            System.arraycopy(bitsToBytes(decrypted), 0, plain, b * 8, 8);
        }
        String decryptedText = new String(unpad(plain), StandardCharsets.UTF_8);

        System.out.println("\n" + "=".repeat(60));
        System.out.println("Original text  : " + text);
        System.out.println("Decrypted text : " + decryptedText);
        System.out.println(decryptedText.equals(text) ? "MATCH" : "MISMATCH");

        in.close();
    }
}
