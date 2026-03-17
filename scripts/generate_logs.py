import pandas as pd
import random
from faker import Faker
from datetime import datetime, timedelta
from tqdm import tqdm

fake = Faker()

num_logs = 2000000   # change if needed

hosts = [f"host{i}" for i in range(1,11)]
users = ["admin","root","user1","user2","guest","developer","service"]
processes = ["ssh","bash","python","nginx","apache","systemd","cron"]
event_types = ["login","process_start","file_change","network_connection"]

start_time = datetime(2026,1,1)

data = []

for i in tqdm(range(num_logs)):

    timestamp = start_time + timedelta(seconds=random.randint(0,1209600))

    host = random.choice(hosts)

    user = random.choice(users)

    process = random.choice(processes)

    src_ip = fake.ipv4()

    dst_ip = fake.ipv4()

    event = random.choice(event_types)

    outcome = random.choice(["success","failure"])

    data.append([
        timestamp,
        host,
        event,
        src_ip,
        dst_ip,
        user,
        process,
        outcome
    ])

df = pd.DataFrame(data,columns=[
"timestamp",
"host_id",
"event_type",
"src_ip",
"dst_ip",
"username",
"process_name",
"outcome"
])

df.to_csv("/home/anshu/Wazuh_project/data/wazuh_logs_dataset.csv", index=False)

print("Dataset created")
print("Total logs:",len(df))