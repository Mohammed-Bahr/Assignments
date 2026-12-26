import java.util.Scanner;

/**
 * Helper methods for the RSA program: input handling, bit/block conversions,
 * and the number theory / modular arithmetic routines.
 */
public final class RSAHelpers {

    private RSAHelpers() {
        // utility class: no instances
    }

    // Reads a whole number, asking again if the input is not a number
    public static long read(Scanner in, String message) {
        System.out.print(message);
        while (!in.hasNextLong()) {
            in.next();
            System.out.print("Numbers only. " + message);
        }
        return in.nextLong();
    }

    // Reads a full line, asking again if it is empty or has non-ASCII characters
    public static String readText(Scanner in, String message) {
        while (true) {
            System.out.print(message);
            String text = in.nextLine();
            if (text.isEmpty()) {
                System.out.println("The message cannot be empty.");
            } else if (!isAscii(text)) {
                System.out.println("Use ASCII characters only (English letters, digits, symbols).");
            } else {
                return text;
            }
        }
    }

    public static boolean isAscii(String text) {
        for (char ch : text.toCharArray()) {
            if (ch > 127) return false;
        }
        return true;
    }

    // Writes a value from 0 to 255 as exactly 8 bits
    public static String to8Bits(long value) {
        String bits = Long.toBinaryString(value);
        while (bits.length() < 8) bits = "0" + bits;
        return bits;
    }

    // "HI" becomes "0100100001001001"
    public static String textToBinary(String text) {
        StringBuilder binary = new StringBuilder();
        for (char ch : text.toCharArray()) binary.append(to8Bits(ch));
        return binary.toString();
    }

    // Cuts the bit string into groups of 8 and turns each group into a number
    public static long[] binaryToBlocks(String binary) {
        long[] blocks = new long[binary.length() / 8];
        for (int i = 0; i < blocks.length; i++) {
            blocks[i] = Long.parseLong(binary.substring(i * 8, i * 8 + 8), 2);
        }
        return blocks;
    }

    // C = M^e mod n for every block
    public static long[] encrypt(long[] blocks, long e, long n) {
        long[] cipher = new long[blocks.length];
        for (int i = 0; i < blocks.length; i++) {
            cipher[i] = power(blocks[i], e, n);
        }
        return cipher;
    }

    // M = C^d mod n for every block
    public static long[] decrypt(long[] cipher, long d, long n) {
        long[] blocks = new long[cipher.length];
        for (int i = 0; i < cipher.length; i++) {
            blocks[i] = power(cipher[i], d, n);
        }
        return blocks;
    }

    // Turns every group of 8 bits back into a character
    public static String binaryToText(String binary) {
        StringBuilder text = new StringBuilder();
        for (long block : binaryToBlocks(binary)) text.append((char) block);
        return text.toString();
    }

    public static boolean isPrime(long x) {
        if (x < 2) return false;
        for (long i = 2; i * i <= x; i++) {
            if (x % i == 0) return false;
        }
        return true;
    }

    public static long gcd(long a, long b) {
        while (b != 0) {
            long r = a % b;
            a = b;
            b = r;
        }
        return a;
    }

    // Extended Euclidean Algorithm, prints the table i | ri | qi-1 | si | ti
    public static long inverse(long e, long phi) {
        long r1 = phi, r2 = e;
        long s1 = 1, s2 = 0;
        long t1 = 0, t2 = 1;

        System.out.println();
        System.out.println("Extended Euclidean Algorithm");
        System.out.printf("%3s | %10s | %10s | %11s | %11s%n", "i", "ri", "qi-1", "si", "ti");
        System.out.printf("%3d | %10d | %10s | %11d | %11d%n", 0, r1, "-", s1, t1);
        System.out.printf("%3d | %10d | %10s | %11d | %11d%n", 1, r2, "-", s2, t2);

        int i = 2;
        while (r2 != 0) {
            long Q = r1 / r2;
            long r = r1 - Q * r2;
            long s = s1 - Q * s2;
            long t = t1 - Q * t2;
            System.out.printf("%3d | %10d | %10d | %11d | %11d%n", i, r, Q, s, t);
            r1 = r2;
            r2 = r;
            s1 = s2;
            s2 = s;
            t1 = t2;
            t2 = t;
            i++;
        }
        System.out.println();

        // Check whether the modular inverse exists
        if (r1 != 1) {
            throw new IllegalArgumentException(
                "Modular inverse does not exist."
            );
        }

        // Make d positive if necessary
        long d = t1;
        if (d < 0) d = d + phi;
        return d;
    }

    // Square and multiply: (base ^ exponent) mod n
    public static long power(long base, long exponent, long n) {
        String bits = Long.toBinaryString(exponent);
        long y = 1;
        for (char bit : bits.toCharArray()) {
            y = (y * y) % n;                        // always square
            if (bit == '1') y = (y * base) % n;     // multiply if bit is 1
        }
        return y;
    }
}
