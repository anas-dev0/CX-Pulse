import duckdb

B = "s3://odc-hackathon-tn-2026-assets/Data/lot_teams"
C = "s3://odc-hackathon-tn-2026-assets/Data/competition"


def con(threads=4, mem="8GB"):
    c = duckdb.connect()
    c.execute(f"SET threads={threads}; SET memory_limit='{mem}'; INSTALL httpfs; LOAD httpfs; INSTALL aws; LOAD aws;")
    c.execute("CREATE OR REPLACE SECRET s3 (TYPE s3, PROVIDER credential_chain, REGION 'eu-north-1')")
    return c
