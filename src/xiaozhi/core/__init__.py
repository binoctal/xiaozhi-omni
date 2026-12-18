# The event core (ADR 0002): state that survives restarts, a bus that
# carries what happened, and nothing else. S1 lays state + audit + bus;
# channels (S2), the plugin registry (S3) and the composition root (S4)
# grow around them.
