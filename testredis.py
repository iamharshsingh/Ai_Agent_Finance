from langgraph.checkpoint.redis import RedisSaver

REDIS_URL = "redis://localhost:6379"
memory = RedisSaver(REDIS_URL)

user_id = "user_123"
checkpoint_ns = "finance_research"
checkpoint_id = "thread_test"

test_state = {"message": "hello redis checkpoint"}

# Correct call using structured config
memory._dump_checkpoint({
    "configurable": {
        "thread_id": user_id,
        "checkpoint_ns": checkpoint_ns,
        "checkpoint_id": checkpoint_id
    },
    "state": test_state
})

print("✅ Checkpoint saved manually.")
