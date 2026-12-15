# Can the handbook answer this?

## Chunk boundaries

12 sections retain their titles and IDs. Splitting the same text every 200
characters produces 15 chunks. Offsets use LF newlines. These are
three unedited examples.

**F03** begins inside a word at offset 400.

~~~text
ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl
~~~

**F04** begins inside a word at offset 600.

~~~text
aced.

## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery
~~~

**F06** begins inside a word at offset 1000.

~~~text
und of up to 100 percent of the affected item value and the restaurant is flagged for review.

## P05 - Failed Payments with Amount Deducted
If money is deducted but the order is not confirmed, the am
~~~

A fragment can separate a number from its condition or splice compensation
into a different rule. Even a retrieval hit can therefore mislead a reader.

## Retrieval

MiniLM vectors have 384 dimensions. Across 180 section × fixed vector
pairs the maximum absolute cosine difference from scikit-learn was 6.6613381e-16.
Each question is embedded once per search. The keyword baseline counts distinct
shared lowercase words after English stop-word removal. Ties keep document order.

| method   | hit@1          | hit@3          |
|----------|----------------|----------------|
| section  | 10/12 (83.33%) | 11/12 (91.67%) |
| fixed    | 10/12 (83.33%) | 11/12 (91.67%) |
| keyword  | 5/12 (41.67%)  | 8/12 (66.67%)  |

A fixed hit requires any character overlap with the expected section.
Parentheses give the policies touched by the top fixed chunk.

| question                                                              | expected   | section   | fixed          | keyword   |
|-----------------------------------------------------------------------|------------|-----------|----------------|-----------|
| My food reached after an hour, do I get anything for the wait?        | P01        | P04       | F05 (P03, P04) | P04       |
| How long until the money is back in my bank account after cancelling? | P02        | P02       | F03 (P02)      | P05       |
| They forgot to include my raita                                       | P03        | P03       | F04 (P02, P03) | P01       |
| The biryani was stone cold and soggy when it arrived                  | P04        | P04       | F05 (P03, P04) | P04       |
| Amount debited from my UPI but the order did not go through           | P05        | P05       | F06 (P04, P05) | P02       |
| Can I pay by cash for a 3000 rupee order?                             | P06        | P06       | F08 (P06, P07) | P01       |
| I changed my mind right after placing the order, any charge?          | P07        | P07       | F09 (P07)      | P07       |
| Can I use two coupons together?                                       | P08        | P08       | F10 (P07, P08) | P01       |
| I got a new SIM and need to update my registered number               | P09        | P09       | F11 (P08, P09) | P09       |
| The app freezes whenever I open the cart                              | P10        | P10       | F13 (P10, P11) | P10       |
| Do Gold members pay delivery fee on small orders?                     | P11        | P11       | F08 (P06, P07) | P11       |
| Nobody solved my issue for three days, who do I talk to?              | P12        | P03       | F15 (P12)      | P02       |

### Where the correct policy first appears

Ranks count from one. A miss means the policy is absent from the first three results.

| expected   | section   | fixed   | keyword   |
|------------|-----------|---------|-----------|
| P01        | 2         | 2       | 2         |
| P02        | 1         | 1       | miss      |
| P03        | 1         | 1       | 3         |
| P04        | 1         | 1       | 1         |
| P05        | 1         | 1       | 3         |
| P06        | 1         | 1       | miss      |
| P07        | 1         | 1       | 1         |
| P08        | 1         | 1       | miss      |
| P09        | 1         | 1       | 1         |
| P10        | 1         | 1       | 1         |
| P11        | 1         | miss    | 1         |
| P12        | miss      | 1       | miss      |

### Why the first result went wrong

- P01. “Food” and “hour” attract the food-quality reporting window in both semantic searches. The question omits the promised ETA.
- P02. Keywords match money deducted, missing the link from money back to an approved refund.
- P03. “Forgot” and “raita” imply a missing item without naming that category.
- P05. “UPI” favours refund timelines. “Debited” means deducted here.
- P06. P01 matches “order” and P06 matches “cash”. The exact-word baseline misses the plural “orders” and the tie goes to the earlier section.
- P08. Coupons and promo codes are synonyms that share no literal token.
- P11. The top fixed chunk emphasises payment and order value, losing the Gold condition.
- P12. “Solved” and “talk to” imply escalation without saying unresolved or senior executive. The section search favours an item problem.

## Abstention audit

The largest outside score was 0.1381 and the smallest
inside score was 0.2763. A single **MIN_SCORE = 0.20**
sits between them. All queries below this threshold receive the exact refusal.

| query                                                                 | nearest   |   cosine | answer ending or refusal           |
|-----------------------------------------------------------------------|-----------|----------|------------------------------------|
| My food reached after an hour, do I get anything for the wait?        | P04       | 0.445999 | [P04]                              |
| How long until the money is back in my bank account after cancelling? | P02       | 0.533959 | [P02]                              |
| They forgot to include my raita                                       | P03       | 0.307988 | [P03]                              |
| The biryani was stone cold and soggy when it arrived                  | P04       | 0.276282 | [P04]                              |
| Amount debited from my UPI but the order did not go through           | P05       | 0.519016 | [P05]                              |
| Can I pay by cash for a 3000 rupee order?                             | P06       | 0.550656 | [P06]                              |
| I changed my mind right after placing the order, any charge?          | P07       | 0.408788 | [P07]                              |
| Can I use two coupons together?                                       | P08       | 0.424649 | [P08]                              |
| I got a new SIM and need to update my registered number               | P09       | 0.490538 | [P09]                              |
| The app freezes whenever I open the cart                              | P10       | 0.530621 | [P10]                              |
| Do Gold members pay delivery fee on small orders?                     | P11       | 0.662287 | [P11]                              |
| Nobody solved my issue for three days, who do I talk to?              | P03       | 0.332236 | [P03]                              |
| What is the capital of Australia?                                     | P11       | 0.020692 | No policy found for this question. |
| Recommend a good laptop under 60000 rupees                            | P10       | 0.138074 | No policy found for this question. |
| How do I invest in mutual funds?                                      | P02       | 0.046191 | No policy found for this question. |

Correct policy citations **10/12**. Wrongly refused **0/12**.
Correct outside refusals **3/3**. This small set informed the threshold,
so the refusal rate needs testing on new topics. A high score does not guarantee
that a selected policy applies.

## Why retrieve the handbook?

1. An editor can change a delay limit in one policy and rebuild the index.
2. The same question can then be checked against the revised clause immediately.
3. A citation lets care staff inspect the source and spot the wrong rule.
4. Fine-tuning for every edit costs time and can preserve an obsolete amount.
5. An explicit score gate makes missing coverage measurable.
6. Refund prediction instead needs labelled outcomes to estimate risk from order features.
7. A handbook describes entitlements and cannot supply that empirical probability.
