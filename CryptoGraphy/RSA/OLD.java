// in case mostafa need it

import java.util.Arrays;
import java.util.Scanner;

public class RSA {

    static Scanner in = new Scanner(System.in);

    public static void main(String[] args) {

        // ===== RECEIVER: key generation =====

        // Step 1: choose two different primes
        long p, q;
        while (true) {
            p = read("Enter prime p (example 61): ");
            q = read("Enter prime q (example 53): ");
            if (!isPrime(p) || !isPrime(q)) {
                System.out.println("Both p and q must be prime.");
            } else if (p == q) {
                System.out.println("p and q must be different.");
            } else if (p > 50000 || q > 50000) {
                System.out.println("Use primes up to 50000 to avoid overflow.");
            } else if (p * q <= 255) {
                System.out.println("n = p * q must be above 255 for 8-bit blocks. Choose larger primes.");
            } else {
                break;
            }
        }

        // Step 2: compute n
        long n = p * q;

        // Step 3: compute phi
        long phi = (p - 1) * (q - 1);
        System.out.println("n = " + n + ", phi = " + phi);

        // Step 4: choose e, where 1 < e < phi and gcd(e, phi) = 1
        long e;
        while (true) {
            e = read("Enter e (example 17): ");
            if (e > 1 && e < phi && gcd(e, phi) == 1) break;
            System.out.println("e must be between 1 and phi, with gcd(e, phi) = 1.");
        }

        // Step 5: compute d = e^-1 mod phi
        long d = inverse(e, phi);

        // Step 6: publish the public key, keep the private key
        System.out.println("Public key  (e, n) = (" + e + ", " + n + ")");
        System.out.println("Private key (d, n) = (" + d + ", " + n + ")");

        // ===== SENDER: encryption =====
        in.nextLine(); // skip the Enter left over after typing e
        String text = readText("\nEnter plaintext message: ");

        String binary = textToBinary(text);
        long[] blocks = binaryToBlocks(binary);
        long[] cipher = encrypt(blocks, e, n);

        System.out.println("Original text : " + text);
        System.out.print("Binary        :");
        for (long block : blocks) System.out.print(" " + to8Bits(block));
        System.out.println();
        System.out.println("Integer blocks: " + Arrays.toString(blocks));
        System.out.println("Ciphertext    : " + Arrays.toString(cipher));

        // ===== RECEIVER: decryption =====
        long[] decrypted = decrypt(cipher, d, n);

        StringBuilder decryptedBinary = new StringBuilder();
        for (long block : decrypted) decryptedBinary.append(to8Bits(block));
        String result = binaryToText(decryptedBinary.toString());

        System.out.println("Decrypted blocks: " + Arrays.toString(decrypted));
        System.out.println("Decrypted text  : " + result);

        // Verify that decryption returned the original message
        if (result.equals(text)) {
            System.out.println("Verification: SUCCESS");
        } else {
            System.out.println("Verification: FAILED");
        }
    }

    // Reads a whole number, asking again if the input is not a number
    static long read(String message) {
        System.out.print(message);
        while (!in.hasNextLong()) {
            in.next();
            System.out.print("Numbers only. " + message);
        }
        return in.nextLong();
    }

    // Reads a full line, asking again if it is empty or has non-ASCII characters
    static String readText(String message) {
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

    static boolean isAscii(String text) {
        for (char ch : text.toCharArray()) {
            if (ch > 127) return false;
        }
        return true;
    }

    // Writes a value from 0 to 255 as exactly 8 bits
    static String to8Bits(long value) {
        String bits = Long.toBinaryString(value);
        while (bits.length() < 8) bits = "0" + bits;
        return bits;
    }

    // "HI" becomes "0100100001001001"
    static String textToBinary(String text) {
        StringBuilder binary = new StringBuilder();
        for (char ch : text.toCharArray()) binary.append(to8Bits(ch));
        return binary.toString();
    }

    // Cuts the bit string into groups of 8 and turns each group into a number
    static long[] binaryToBlocks(String binary) {
        long[] blocks = new long[binary.length() / 8];
        for (int i = 0; i < blocks.length; i++) {
            blocks[i] = Long.parseLong(binary.substring(i * 8, i * 8 + 8), 2);
        }
        return blocks;
    }

    // C = M^e mod n for every block
    static long[] encrypt(long[] blocks, long e, long n) {
        long[] cipher = new long[blocks.length];
        for (int i = 0; i < blocks.length; i++) {
            cipher[i] = power(blocks[i], e, n);
        }
        return cipher;
    }

    // M = C^d mod n for every block
    static long[] decrypt(long[] cipher, long d, long n) {
        long[] blocks = new long[cipher.length];
        for (int i = 0; i < cipher.length; i++) {
            blocks[i] = power(cipher[i], d, n);
        }
        return blocks;
    }

    // Turns every group of 8 bits back into a character
    static String binaryToText(String binary) {
        StringBuilder text = new StringBuilder();
        for (long block : binaryToBlocks(binary)) text.append((char) block);
        return text.toString();
    }

    static boolean isPrime(long x) {
        if (x < 2) return false;
        for (long i = 2; i * i <= x; i++) {
            if (x % i == 0) return false;
        }
        return true;
    }

    static long gcd(long a, long b) {
        while (b != 0) {
            long r = a % b;
            a = b;
            b = r;
        }
        return a;
    }

    // Extended Euclidean Algorithm, prints the table i | ri | qi-1 | si | ti
    static long inverse(long e, long phi) {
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
    static long power(long base, long exponent, long n) {
        String bits = Long.toBinaryString(exponent);
        long y = 1;
        for (char bit : bits.toCharArray()) {
            y = (y * y) % n;                        // always square
            if (bit == '1') y = (y * base) % n;     // multiply if bit is 1
        }
        return y;
    }
}
