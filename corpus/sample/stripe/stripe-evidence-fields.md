---
doc_id: stripe-evidence-fields
title: Stripe dispute evidence fields by category (sample summary)
network: stripe
based_on: stripe-dispute-categories, stripe-reason-code-requirements
---
# Stripe dispute evidence fields by category

## Fraudulent disputes
Show that the real cardholder made or benefited from the purchase. Useful evidence fields:
`customer_purchase_ip`, `billing_address`, `customer_email_address`, `access_activity_log`
for digital products, and `shipping_documentation` showing delivery to the cardholder's
billing address. Include any prior undisputed payments by the same customer.

## Product not received disputes
Prove the goods or service reached the customer. For physical goods use `shipping_carrier`,
`shipping_tracking_number`, `shipping_date`, `shipping_address` and, when available,
`customer_signature` for signed delivery. For digital goods or services use
`access_activity_log` or `service_documentation` that shows the customer logged in,
downloaded or used the service after purchase.

## Product unacceptable disputes
Show that the product matched its description and that the customer did not return it or
follow the return policy. Use `product_description`, `refund_policy`,
`refund_policy_disclosure`, `refund_refusal_explanation` and `customer_communication`.

## Subscription canceled disputes
Show that the customer agreed to recurring billing, that the cancellation policy was
disclosed before purchase, and that they did not cancel before the charge, or kept using
the service afterwards. Use `cancellation_policy`, `cancellation_policy_disclosure`,
`cancellation_rebuttal`, `access_activity_log` and `customer_communication`.

## Credit not processed disputes
Show that the refund was already issued, or that the customer is not entitled to one
under the refund policy they saw before buying. Use `refund_policy`,
`refund_policy_disclosure` and `refund_refusal_explanation`.

## Duplicate disputes
Show that the two payments were for separate purchases, or that the duplicate was already
refunded. Use `duplicate_charge_id` for the other payment, `duplicate_charge_explanation`
and `duplicate_charge_documentation`, such as two separate receipts.

## Anything else
`uncategorized_text` and `uncategorized_file` hold evidence that fits no other field. Keep
the response focused: evidence unrelated to the reason code rarely helps.
