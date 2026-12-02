---
doc_id: visa-fraud-card-absent
title: Visa 10.4 other fraud, card-absent environment (sample summary)
network: visa
based_on: visa-core-rules
---
# Visa 10.4: other fraud, card-absent environment

## What the claim means
The cardholder says they did not take part in or authorize an online, phone or mail
order purchase. Reason code 10.4 is the most common fraud code for e-commerce merchants.

## When the dispute is invalid
A 10.4 dispute should not be raised when the transaction was authenticated with
3-D Secure (Visa Secure) and the liability shifted to the issuer. If the payment was
authenticated, say so and provide the authentication result. An address verification (AVS)
match alone does not prove the cardholder made the purchase.

## Compelling Evidence 3.0
Visa's Compelling Evidence 3.0 rules let a merchant show that the same cardholder made
earlier purchases that were never disputed. The merchant identifies at least two prior
undisputed transactions on the same card, made between 120 and 365 days before the
disputed transaction. The prior and disputed transactions must share at least two data
elements, and at least one of them must be the customer's IP address or device ID
(device fingerprint). The other elements can be the shipping address or the customer's
account or user ID. When the evidence qualifies, liability moves back to the issuer.

## Other useful evidence
Proof that the cardholder's account was used for the purchase (logged-in user ID,
purchase history), delivery to the cardholder's billing address, communication with the
cardholder about the order, and evidence that the cardholder used the digital goods or
service after the purchase.
