import re
import json

log = open("your_log.txt").read()

pattern = r"best_config\s+\|\s+λ=(\d\.\d)\s+\|\s+(\d+\.\d)%\s+\|\s+cost=(\d+\.\d+)"

matches = re.findall(pattern, log)

frontier = []
for lam, acc, cost in matches:
    frontier.append({
        "cost": float(cost),
        "acc": float(acc)/100,
        "lambda": float(lam)
    })

with open("frontier.json", "w") as f:
    json.dump(frontier, f, indent=2)