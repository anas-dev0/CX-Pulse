"""One pass over every SmartCare data-session file -> per (customer, day, cell) event counts.
Counts of good / degraded / bad sessions per indicator are kept, so formula thresholds can be
applied later without re-reading the 14 GB of session files."""
import sys, time
from common import con, B, C

prod = sys.argv[1]                                   # mobile | maxbox
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 4
pattern = sys.argv[3] if len(sys.argv) > 3 else "*"  # one day file at a time keeps memory low on the shared box
tag = prod if pattern == "*" else f"{prod}_{pattern}"
c = con(threads=threads, mem="6GB")
c.execute("SET preserve_insertion_order=false")
t = time.time()
c.execute(f"CREATE TABLE cust AS SELECT msisdn FROM read_csv_auto('{C}/t3_segmentation/customers.csv')")

NUM = ["ul_traffic_kb", "dl_traffic_kb", "ul_thr_kbps", "dl_thr_kbps", "ul_packet_loss_pct", "dl_packet_loss_pct",
       "ul_delay_ms", "dl_delay_ms", "ul_rtt_us", "dl_rtt_us", "ul_tcp_retrans_pct", "dl_tcp_retrans_pct",
       "get_requests", "get_success", "post_requests", "post_success", "page_response_delay_ms",
       "page_browsing_delay_ms", "dns_delay_ms", "dns_retrans", "initial_buffer_delay_ms", "stall_count",
       "stall_duration_ms", "interactive_delay_ms", "call_duration_s", "ul_voip_quality", "dl_voip_quality",
       "ul_jitter_ms", "dl_jitter_ms"]
TYPES = "{" + ", ".join(f"'{n}': 'DOUBLE'" for n in NUM) + ", 'dns_response_code': 'VARCHAR', 'failure_cause': 'VARCHAR'}"
SRC = (f"read_csv('{B}/smartcare_userplane/{prod}/up_{prod}_{pattern}.csv.gz', auto_detect=true, sample_size=200000, "
       f"union_by_name=true, types={TYPES})")

q = f"""
COPY (
SELECT u.msisdn, CAST(u.start_time AS DATE) AS day, coalesce(u.cell, '?') AS cell,
  count(*) AS n, sum(dl_traffic_kb) AS dl_kb,
  count(*) FILTER (rat = 'GERAN') AS n_2g, count(*) FILTER (rat = 'UTRAN') AS n_3g,
  count(*) FILTER (rat = 'EUTRAN') AS n_4g, count(*) FILTER (rat = 'NR') AS n_5g,
  -- throughput, only on sessions that move enough data for the rate to mean something
  count(*) FILTER (dl_traffic_kb >= 1000 AND dl_thr_kbps > 0) AS thr_n,
  sum(ln(greatest(dl_thr_kbps, 1))) FILTER (dl_traffic_kb >= 1000 AND dl_thr_kbps > 0) AS thr_lnsum,
  count(*) FILTER (dl_traffic_kb >= 1000 AND dl_thr_kbps < 500) AS thr_lt500,
  count(*) FILTER (dl_traffic_kb >= 1000 AND dl_thr_kbps < 1000) AS thr_lt1000,
  count(*) FILTER (dl_traffic_kb >= 1000 AND dl_thr_kbps < 2000) AS thr_lt2000,
  count(*) FILTER (dl_traffic_kb >= 1000 AND dl_thr_kbps < 5000) AS thr_lt5000,
  count(*) FILTER (ul_traffic_kb >= 200 AND ul_thr_kbps > 0) AS ulthr_n,
  count(*) FILTER (ul_traffic_kb >= 200 AND ul_thr_kbps < 100) AS ulthr_lt100,
  -- latency: dl_rtt_us (dl_delay_ms is not a latency)
  count(dl_rtt_us) AS rtt_n, sum(dl_rtt_us) / 1000.0 AS rtt_sum_ms,
  count(*) FILTER (dl_rtt_us > 100000) AS rtt_gt100, count(*) FILTER (dl_rtt_us > 200000) AS rtt_gt200,
  count(*) FILTER (dl_rtt_us > 500000) AS rtt_gt500,
  -- transport quality
  count(dl_tcp_retrans_pct) AS rtx_n, sum(dl_tcp_retrans_pct) AS rtx_sum,
  count(*) FILTER (dl_tcp_retrans_pct > 1) AS rtx_gt1, count(*) FILTER (dl_tcp_retrans_pct > 5) AS rtx_gt5,
  count(*) FILTER (ul_tcp_retrans_pct > 5) AS ulrtx_gt5,
  count(dl_packet_loss_pct) AS loss_n, count(*) FILTER (dl_packet_loss_pct > 0) AS loss_gt0,
  count(*) FILTER (dl_packet_loss_pct > 1) AS loss_gt1, count(*) FILTER (ul_packet_loss_pct > 1) AS ulloss_gt1,
  count(ul_jitter_ms) AS jit_n, count(*) FILTER (ul_jitter_ms > 100) AS uljit_gt100,
  count(*) FILTER (dl_jitter_ms > 30) AS dljit_gt30,
  -- web, dns, http
  count(dns_response_code) AS dns_n, count(*) FILTER (dns_response_code <> '0') AS dns_fail,
  count(*) FILTER (dns_delay_ms > 100) AS dns_slow,
  count(page_browsing_status) AS page_n, count(*) FILTER (page_browsing_status = 'Failure') AS page_fail,
  count(*) FILTER (page_response_status = 'Failure') AS resp_fail,
  sum(get_requests) AS get_req, sum(get_success) AS get_ok, sum(post_requests) AS post_req, sum(post_success) AS post_ok,
  count(*) FILTER (page_response_delay_ms > 0) AS presp_n, count(*) FILTER (page_response_delay_ms > 1000) AS presp_gt1s,
  count(*) FILTER (page_browsing_delay_ms > 3000) AS pbrow_gt3s,
  count(failure_cause) AS http_n, count(*) FILTER (left(failure_cause, 1) IN ('4', '5')) AS http_err,
  -- streaming, IM, VoIP (sparse)
  count(stall_count) AS strm_n, count(*) FILTER (stall_count > 0) AS strm_stall, sum(stall_duration_ms) AS stall_ms,
  count(interactive_delay_ms) AS im_n, count(*) FILTER (interactive_delay_ms > 200) AS im_slow,
  sum(interactive_delay_ms) AS im_sum,
  count(dl_voip_quality) AS voip_n, sum(dl_voip_quality) AS voipq_sum
FROM {SRC} u
SEMI JOIN cust USING (msisdn)
GROUP BY ALL
) TO 'data/up_{tag}.parquet' (FORMAT parquet)"""
c.execute(q)
print(tag, "done", round(time.time() - t), "s",
      c.execute(f"SELECT count(*), count(DISTINCT msisdn), min(day), max(day) FROM 'data/up_{tag}.parquet'").fetchall(),
      flush=True)
