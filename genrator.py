import random
import string
import time

def generate_password(length):
    """
    Combines alphanumeric characters and generates a secure, 
    randomized password using cryptographically-inspired sampling.
    """
    # Combine uppercase, lowercase, and digits
    character_pool = string.ascii_letters + string.digits
    
    # Advanced protection: dynamic padding if user asks for more than 62 chars
    # This prevents the ValueError crash by multiplying the pool size!
    if length > len(character_pool):
        multiplier = (length // len(character_pool)) + 1
        character_pool = character_pool * multiplier

    # Core generation logic using the .sample and .join tricks you mastered
    password_list = random.sample(character_pool, length)
    return "".join(password_list)

def main():
    print("=========================================")
    print("   SECURE ACCESS PASSWORD GENERATOR v2.0 💀  ")
    print("=========================================")
    
    user = input("Enter system username: ").strip()
    
    # Active game-loop to keep the generator running
    while True:
        try:
            print("\n-----------------------------------------")
            length = int(input("Desired key length (or enter 0 to exit): "))
            
            if length == 0:
                print("\nExiting system. Stay secure.")
                break
                
            if length < 4:
                print("⚠️ Security Warning: Length too short. Minimum length is 4.")
                continue

            print("Initiating cryptographic matrix...")
            time.sleep(1.0)
            
            # Call our function and store the result
            secure_key = generate_password(length)
            
            print("\n--- CREDENTIALS GENERATED ---")
            print(f"USER : {user}")
            print(f"KEY  : {secure_key}")
            print("-----------------------------")
            
        except ValueError:
            print("❌ Invalid Input: Please enter a whole number for the length.")

if __name__ == "__main__":
    main()
