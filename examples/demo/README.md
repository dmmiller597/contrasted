# Offline annotation demo

Install ContrasTED, then run this command from the repository or extracted
source distribution. The 20 query sequences and precomputed AA∥3Di vectors
come from the locked CATH v4.4 S20 test split.

```sh
contrasted annotate \
  --input examples/demo/queries.fasta \
  --embedding-dir examples/demo/embeddings \
  --head examples/demo/demo_head.pt --index examples/demo/demo_index.pt \
  --device cpu --num-threads 1 --no-distance --confidence \
  --output demo_annotations.tsv
diff examples/demo/expected_annotations.tsv demo_annotations.tsv
```

The demo retains 16 hidden units from the production head and uses an 18-domain
reference index. It has 18 self-hits, one rejection on distance, and one rejection
on length ratio. The TSV uses annotation and confidence columns so it can be
compared byte for byte across hosts. Omit `--no-distance` to inspect distances.

Use the production head and full CATH S95 index to annotate your own queries.
Foldseek must be available for PDB input, and ProstT5 is fetched on first use.
Before the Zenodo record is set, provide an asset mirror with
`contrasted download --url https://your-mirror.example/files`.

```sh
contrasted download && contrasted annotate \
  --input queries.fasta --pdb-dir domains/ --output annotations.tsv
```

To regenerate the example from the manuscript inputs, run the following from
the repository root with the locked S20 split, CATH embedding store and seed-40
head in place. Use a fresh output directory.

```sh
python reproduce/release/build_offline_demo.py --output /tmp/contrasted-demo
diff examples/demo/expected_annotations.tsv /tmp/contrasted-demo/expected_annotations.tsv
```
