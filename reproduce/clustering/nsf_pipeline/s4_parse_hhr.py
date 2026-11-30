"""Parse HHblits .hhr summary tables (all queries) into one table: query, target, prob, evalue, score, cols, qstart, qend, qlen, tstart, tend, tlen.
Usage: b03_parse_hhr.py HHR_DIR OUT_TSV_GZ"""
import os, re, sys, gzip
from multiprocessing import Pool

D, OUT = sys.argv[1], sys.argv[2]
ROW = re.compile(r"^\s*\d+\s+(\S+).*?\s+(\d+\.?\d*)\s+(\S+)\s+\S+\s+(\S+)\s+\S+\s+(\d+)\s+(\d+)-(\d+)\s+(\d+)-(\d+)\s*\((\d+)\)\s*$")


def parse(fn):
    q, qlen, out, on = None, None, [], False
    with open(os.path.join(D, fn)) as f:
        for l in f:
            if l.startswith("Query "):
                q = l.split()[1]
            elif l.startswith("Match_columns"):
                qlen = l.split()[1]
            elif l.startswith(" No Hit"):
                on = True
            elif on:
                if not l.strip():
                    break
                m = ROW.match(l)
                if m and m.group(1) != q:
                    t, p, e, s, c, qs, qe, ts, te, tl = m.groups()
                    out.append(f"{q}\t{t}\t{p}\t{e}\t{s}\t{c}\t{qs}\t{qe}\t{qlen}\t{ts}\t{te}\t{tl}\n")
    return out


if __name__ == "__main__":
    files = os.listdir(D); n = 0
    with Pool(64) as p, gzip.open(OUT, "wt") as o:
        o.write("query\ttarget\tprob\tevalue\tscore\tcols\tqstart\tqend\tqlen\ttstart\ttend\ttlen\n")
        for rows in p.imap_unordered(parse, files, chunksize=200):
            o.writelines(rows); n += len(rows)
    print(f"parsed {len(files):,} hhr, {n:,} hits")
