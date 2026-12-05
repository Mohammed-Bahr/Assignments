/**
 * Small bit / byte conversion helpers shared by the DES implementation.
 *
 * Bits are represented as {@code int[]} where every element is either 0 or 1,
 * MSB first, so a bit string is just a plain array of 0/1 values.
 */
import java.nio.charset.StandardCharsets;

public final class BitUtils {

    private BitUtils() {
        // utility class: no instances
    }

    // ----------------------------------------------------------------------
    // Bit-level operations
    // ----------------------------------------------------------------------

    /** Output bit i = input bit table[i] (tables are 1-indexed). */
    public static int[] permute(int[] in, int[] table) {
        int[] out = new int[table.length];
        for (int i = 0; i < table.length; i++) {
            out[i] = in[table[i] - 1];
        }
        return out;
    }

    public static int[] xor(int[] a, int[] b) {
        int[] out = new int[a.length];
        for (int i = 0; i < a.length; i++)
            out[i] = a[i] ^ b[i];
        return out;
    }

    public static int[] rotateLeft(int[] in, int n) {
        int[] out = new int[in.length];
        for (int i = 0; i < in.length; i++) {
            out[i] = in[(i + n) % in.length];
        }
        return out;
    }

    public static int[] rotateRight(int[] bits, int n) {
        int len = bits.length;
        n %= len;

        int[] out = new int[len];

        System.arraycopy(bits, len - n, out, 0, n);
        System.arraycopy(bits, 0, out, n, len - n);

        return out;
    }

    public static int[] concat(int[] a, int[] b) {
        int[] out = new int[a.length + b.length];
        System.arraycopy(a, 0, out, 0, a.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }

    // ----------------------------------------------------------------------
    // Type conversions
    // ----------------------------------------------------------------------

    /** bytes -> bits (8 bits per byte, MSB first). */
    public static int[] bytesToBits(byte[] bytes) {
        int[] bits = new int[bytes.length * 8];
        for (int i = 0; i < bytes.length; i++) {
            for (int b = 0; b < 8; b++) {
                bits[i * 8 + b] = (bytes[i] >> (7 - b)) & 1;
            }
        }
        return bits;
    }

    /** bits -> bytes (8 bits per byte, MSB first). */
    public static byte[] bitsToBytes(int[] bits) {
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
    public static String bin(int[] bits, int group) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < bits.length; i++) {
            if (i > 0 && i % group == 0)
                sb.append(' ');
            sb.append(bits[i]);
        }
        return sb.toString();
    }

    /** bits (length multiple of 4) -> hex text. */
    public static String hex(int[] bits) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < bits.length; i += 4) {
            int v = (bits[i] << 3) | (bits[i + 1] << 2) | (bits[i + 2] << 1) | bits[i + 3];
            sb.append(Integer.toHexString(v).toUpperCase());
        }
        return sb.toString();
    }

    public static String bytesToHex(byte[] bytes) {
        StringBuilder sb = new StringBuilder();
        for (byte b : bytes)
            sb.append(String.format("%02X", b & 0xFF));
        return sb.toString();
    }

    public static byte[] hexToBytes(String hex) {
        byte[] out = new byte[hex.length() / 2];
        for (int i = 0; i < out.length; i++) {
            out[i] = (byte) Integer.parseInt(hex.substring(2 * i, 2 * i + 2), 16);
        }
        return out;
    }


    // ----------------------------------------------------------------------
    // Input handling
    // ----------------------------------------------------------------------



    /** PKCS#5 padding: always adds 1..8 bytes so the length is a multiple of 8. */
    public static byte[] pad(byte[] data) {
        int padLen = 8 - (data.length % 8);
        byte[] out = Arrays.copyOf(data, data.length + padLen);
        for (int i = data.length; i < out.length; i++)
            out[i] = (byte) padLen;
        return out;
    }

    public static byte[] unpad(byte[] data) {
        int padLen = data[data.length - 1] & 0xFF;
        if (padLen < 1 || padLen > 8 || padLen > data.length)
            return data;
        return Arrays.copyOf(data, data.length - padLen);
    }

    /** Key: exactly 8 ASCII characters, or exactly 16 hex digits. */
    public static byte[] parseKey(String raw) {
        String s = raw.trim();
        if (s.matches("[0-9a-fA-F]{16}")) {
            return BitUtils.hexToBytes(s);
        }
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        if (bytes.length == 8) {
            return bytes;
        }
        return null;
    }
}
