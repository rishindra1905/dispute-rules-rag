---
doc_id: stripe-dispute-lifecycle
title: Stripe dispute lifecycle (sample summary)
network: stripe
based_on: stripe-disputes-overview, stripe-responding
---
# Stripe dispute lifecycle

## Inquiries and chargebacks
A dispute starts when a cardholder questions a payment with their card issuer. Some
disputes begin as an inquiry (also called a retrieval request), where the issuer asks
for information before deciding whether to file a formal chargeback. Responding to an
inquiry quickly can stop it from becoming a chargeback.

A formal chargeback reverses the payment. Stripe withdraws the disputed amount and a
dispute fee from the business balance when the chargeback is opened.

## Evidence deadline
Every dispute has an evidence due date, shown in the Dashboard and in the API field
`evidence_details.due_by`. The deadline set by Stripe is earlier than the card network's
own deadline because Stripe needs time to send the response to the network. If no
evidence is submitted by the due date, the dispute is lost automatically.

## Submitting evidence once
Evidence is submitted once per dispute. You can save a draft and keep adding files
until you submit, but after submission the response cannot be edited. Gather every
document first, then submit a single complete response.

## Outcomes and timing
After submission, the card issuer reviews the evidence. The decision can take
two to three months. If the dispute is won, the disputed amount is returned to the
balance. If it is lost, the funds stay with the cardholder. Accepting a dispute
instead of challenging it closes it as lost right away.

## Accepting a dispute
Accepting is reasonable when the claim is valid or when the evidence available is too
weak to change the outcome. Accepting avoids the effort of a response but the dispute
fee is usually not returned.
