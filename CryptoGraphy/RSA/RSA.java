import java.util.Arrays;
import java.util.Scanner;

public class RSA {

    static Scanner in = new Scanner(System.in);

    public static void main(String[] args) {
        
        // ===== RECEIVER: key generation =====

        // Step 1: choose two different primes
        long p, q;
        while (true) {
            p = RSAHelpers.read(in, "Enter prime p (example 61): ");
            q = RSAHelpers.read(in, "Enter prime q (example 53): ");
            if (!RSAHelpers.isPrime(p) || !RSAHelpers.isPrime(q)) {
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
            e = RSAHelpers.read(in, "Enter e (example 17): ");
            if (e > 1 && e < phi && RSAHelpers.gcd(e, phi) == 1) break;
            System.out.println("e must be between 1 and phi, with gcd(e, phi) = 1.");
        }

        // Step 5: compute d = e^-1 mod phi
        long d = RSAHelpers.inverse(e, phi);

        // Step 6: publish the public key, keep the private key
        System.out.println("Public key  (e, n) = (" + e + ", " + n + ")");
        System.out.println("Private key (d, n) = (" + d + ", " + n + ")");

        // ===== SENDER: encryption =====
        in.nextLine(); // skip the Enter left over after typing e
        String text = RSAHelpers.readText(in, "\nEnter plaintext message: ");

        String binary = RSAHelpers.textToBinary(text);
        long[] blocks = RSAHelpers.binaryToBlocks(binary);
        long[] cipher = RSAHelpers.encrypt(blocks, e, n);

        System.out.println("Original text : " + text);
        System.out.print("Binary        :");
        for (long block : blocks) System.out.print(" " + RSAHelpers.to8Bits(block));
        System.out.println();
        System.out.println("Integer blocks: " + Arrays.toString(blocks));
        System.out.println("Ciphertext    : " + Arrays.toString(cipher));

        // ===== RECEIVER: decryption =====
        long[] decrypted = RSAHelpers.decrypt(cipher, d, n);

        StringBuilder decryptedBinary = new StringBuilder();
        for (long block : decrypted) decryptedBinary.append(RSAHelpers.to8Bits(block));
        String result = RSAHelpers.binaryToText(decryptedBinary.toString());

        System.out.println("Decrypted blocks: " + Arrays.toString(decrypted));
        System.out.println("Decrypted text  : " + result);

        // Verify that decryption returned the original message
        if (result.equals(text)) {
            System.out.println("Verification: SUCCESS");
        } else {
            System.out.println("Verification: FAILED");
        }
    }
}
