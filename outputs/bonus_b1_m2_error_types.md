## B1 (Part 1) — Arabic Error-Type Analysis (QALB-2014 Test, Official M2 Edit-Graph Alignment)

- **Evaluated sentences:** 968 | **Total gold edits (Annotator 0):** 16,378

### Side-by-Side Comparison: Zero-Shot vs. SFT LoRA (`checkpoint-1821`)

| Error Type | Gold Edits | Share (%) | ZS P | ZS R | ZS F0.5 | SFT TP | SFT FP | SFT FN | SFT P | SFT R | SFT F0.5 | Δ F0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Punctuation | 6,783 | 41.4% | 0.2582 | 0.0602 | 0.1557 | 3,588 | 1,197 | 3,195 | 0.7498 | 0.5290 | 0.6920 | +0.5364 |
| Hamza/Alif | 4,544 | 27.7% | 0.9536 | 0.3666 | 0.7223 | 4,243 | 167 | 301 | 0.9621 | 0.9338 | 0.9563 | +0.2340 |
| Spelling/Lexical | 2,795 | 17.1% | 0.1072 | 0.1098 | 0.1077 | 1,211 | 1,131 | 1,584 | 0.5171 | 0.4333 | 0.4978 | +0.3901 |
| Split/Merge | 1,227 | 7.5% | 0.3167 | 0.2119 | 0.2882 | 1,021 | 44 | 206 | 0.9587 | 0.8321 | 0.9304 | +0.6422 |
| Ta-Marbuta/Ha | 600 | 3.7% | 0.9821 | 0.3667 | 0.7353 | 530 | 17 | 70 | 0.9689 | 0.8833 | 0.9505 | +0.2152 |
| Alif-Maqsura/Ya | 229 | 1.4% | 0.8846 | 0.4017 | 0.7132 | 180 | 12 | 49 | 0.9375 | 0.7860 | 0.9027 | +0.1895 |
| Multi-Orthography | 112 | 0.7% | 0.8529 | 0.2589 | 0.5847 | 88 | 6 | 24 | 0.9362 | 0.7857 | 0.9016 | +0.3170 |
| Insertion/Deletion | 88 | 0.5% | 0.6000 | 0.3409 | 0.5208 | 35 | 22 | 53 | 0.6140 | 0.3977 | 0.5538 | +0.0330 |
| **Overall (Micro)** | **16,378** | **100.0%** | **0.4057** | **0.1839** | **0.3268** | **10,896** | **2,596** | **5,482** | **0.8076** | **0.6653** | **0.7745** | **+0.4476** |

### Top 10 Recurring SFT Over-Corrections (False Positives)

| Rank | Category | Source Span | SFT Predicted Span | Count |
| ---: | --- | --- | --- | ---: |
| 1 | Punctuation | `<EMPTY>` | `،` | 41 |
| 2 | Punctuation | `<EMPTY>` | `.` | 16 |
| 3 | Punctuation | `<EMPTY>` | `؟` | 7 |
| 4 | Punctuation | `<EMPTY>` | `؛` | 5 |
| 5 | Punctuation | `<EMPTY>` | `-` | 4 |
| 6 | Punctuation | `. )` | `. ) .` | 4 |
| 7 | Punctuation | `اللهم عليك` | `، اللهم عليك` | 3 |
| 8 | Punctuation | `-` | `.` | 2 |
| 9 | Punctuation | `{ هم` | `: { هم` | 2 |
| 10 | Hamza/Alif | `اني` | `أني` | 2 |

### Top 10 Recurring SFT Missed Gold Edits (False Negatives)

| Rank | Category | Source Span | Gold Reference Span | Count |
| ---: | --- | --- | --- | ---: |
| 1 | Punctuation | `<EMPTY>` | `،` | 1838 |
| 2 | Punctuation | `<EMPTY>` | `.` | 301 |
| 3 | Punctuation | `.` | `<DEL>` | 231 |
| 4 | Punctuation | `.` | `،` | 104 |
| 5 | Punctuation | `<EMPTY>` | `؟` | 95 |
| 6 | Punctuation | `<EMPTY>` | `:` | 73 |
| 7 | Punctuation | `<EMPTY>` | `-` | 69 |
| 8 | Punctuation | `<EMPTY>` | `؛` | 67 |
| 9 | Punctuation | `؟` | `<DEL>` | 41 |
| 10 | Punctuation | `،` | `.` | 40 |

### Selected Qualitative Wins (SFT LoRA vs. Zero-Shot on QALB-2014 Test)
