import redis

r = redis.from_url("redis://localhost:6379")

print("Ping Redis:", r.ping())

# Save a simple key-value to test saving
r.set("test_checkpoint_key", "This is a test checkpoint value")
print("Saved test key")

# Read back the value to confirm
value = r.get("test_checkpoint_key")
print("Read test key:", value.decode())
