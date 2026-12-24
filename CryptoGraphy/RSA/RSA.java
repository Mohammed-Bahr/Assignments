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
            // p * q must be above 2 * 3, and small enough to avoid overflow
            if (isPrime(p) && isPrime(q) && p != q && p <= 50000 && q <= 50000 && p * q > 6) break;
            System.out.println("Use two different primes up to 50000 (not the pair 2 and 3).");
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
        long m;
        while (true) {
            m = read("Enter plaintext number M (0 <= M < " + n + "): ");
            if (m >= 0 && m < n) break;
            System.out.println("M is out of range.");
        }
        long c = power(m, e, n);          // C = M^e mod n
        System.out.println("Ciphertext C = " + c);

        // ===== RECEIVER: decryption =====
        long result = power(c, d, n);     // M = C^d mod n
        System.out.println("Decrypted M  = " + result);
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

    // Extended Euclidean Algorithm (same steps as the PDF)
    static long inverse(long e, long phi) {
        long r1 = phi, r2 = e;
        long t1 = 0, t2 = 1;

        while (r2 != 0) {
            long Q = r1 / r2;
            long r = r1 - Q * r2;
            long t = t1 - Q * t2;
            r1 = r2;
            r2 = r;
            t1 = t2;
            t2 = t;
        }
        // here r1 = gcd = 1 (already checked when e was chosen)
        if (t1 < 0) t1 = t1 + phi;
        return t1;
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
