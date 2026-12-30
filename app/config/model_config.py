from agents import ModelRetryBackoffSettings, ModelRetrySettings, ModelSettings, retry_policies

model_settings = ModelSettings(
    retry=ModelRetrySettings(
        max_retries=5,
        backoff=ModelRetryBackoffSettings(
            initial_delay=1.0,
            max_delay=10.0,
            multiplier=2.0,
            jitter=True,
        ),
        policy=retry_policies.any(
            retry_policies.provider_suggested(),
            retry_policies.network_error(),
            retry_policies.http_status([408, 429, 500, 502, 503, 504]),
        ),
    )
)
