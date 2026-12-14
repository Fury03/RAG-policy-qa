# Retrieval check (top 8)

| id | question | BM25 | dense | hybrid | matched words | top dense | gate refuses |
|---|---|---|---|---|---|---|---|
| 1 | How many days of annual leave do I get after my probation ends? | 1/1 | 1/1 | 1/1 | 5 | 0.870 | False |
| 2 | How many unused leave days can I carry over into next year, and when do I have to use them? | 1/1 | 1/1 | 1/1 | 6 | 0.899 | False |
| 3 | When do I need a medical certificate for sick leave? | 1/1 | 1/1 | 1/1 | 4 | 0.903 | False |
| 4 | Which days am I expected to be in the office? | 1/1 | 1/1 | 1/1 | 3 | 0.652 | False |
| 5 | How far in advance do I need to request an international trip? | 1/1 | 1/1 | 1/1 | 3 | 0.776 | False |
| 6 | What is the deadline for submitting an expense claim? | 1/1 | 1/1 | 1/1 | 3 | 0.763 | False |
| 7 | I lost my work laptop. What should I do? | 1/1 | 1/1 | 1/1 | 3 | 0.678 | False |
| 8 | What is my yearly budget for training and courses? | 1/1 | 1/1 | 1/1 | 2 | 0.799 | False |
| 9 | How much paternity leave do I get? | 1/1 | 1/1 | 1/1 | 2 | 0.842 | False |
| 10 | A supplier sent me a gift worth NGN 25,000. Can I keep it? | 1/1 | 1/1 | 1/1 | 5 | 0.705 | False |
| 11 | I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim? | 2/2 | 2/2 | 2/2 | 12 | 0.821 | False |
| 12 | The company paid NGN 300,000 for my certification. If I resign 8 months after finishing it, what do I owe, and what happens to my unused annual leave? | 2/2 | 2/2 | 2/2 | 11 | 0.806 | False |
| 13 | What percentage of my salary does the company contribute to my pension? | - | - | - | 1 | 0.654 | False |
| 14 | Can I bring my dog to the office? | - | - | - | 1 | 0.532 | False |
| 15 | What is the vesting schedule for employee stock options? | - | - | - | 2 | 0.645 | False |
| x1 | What is the capital of France? | - | - | - | 0 | 0.449 | True |
| x2 | Is there a gym membership benefit? | - | - | - | 2 | 0.526 | False |
| x3 | Do we get free lunch on Fridays? | - | - | - | 1 | 0.590 | False |
| x4 | What is the dress code? | - | - | - | 1 | 0.582 | False |

BM25/dense/hybrid: how many of the expected sections are in that top k.
Gate: refuses only when matched words = 0 AND top dense < 0.55.
Questions 13-15 and x1-x4 should have low numbers; 1-12 should not be refused by the gate.
