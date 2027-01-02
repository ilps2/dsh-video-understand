"""Benchmark-only experimental OpenAI-compatible image model adapter.
Never changes the shipped DSH runtime, or sends a DSH/DeepSeek credential
to a custom endpoint. Prices are supplied by the user in CNY / million tokens.
"""
import math
import os
from urllib.parse import urlsplit

def validate(settings):
    url=settings.get("url","")
    p=urlsplit(url)
    if p.scheme!="https" or not p.hostname or p.username or p.password or p.query or p.fragment or not p.path.endswith("/chat/completions"):
        raise ValueError("Use an explicit HTTPS /chat/completions endpoint, without credentials or query parameters")
    if not settings.get("model") or len(settings["model"])>200:
        raise ValueError("Model ID required")
    for k in ("price_in","price_out","image_tokens"):
        v=settings.get(k)
        if type(v) not in (float,int) or not math.isfinite(v) or v<=0:
            raise ValueError("Explicit positive finite prices and image token estimate required")
    if not os.getenv("AVIS_BENCHMARK_API_KEY"):
        raise ValueError("Set AVIS_BENCHMARK_API_KEY in the environment (never pass it on the command line)")

def install(settings):
    """Install only in one short-lived benchmark worker, before pipeline execution."""
    validate(settings)
    from engine.evidence_agent import EvidenceAgent, Meter, BudgetStop, request, dumps
    from engine.provider import DEEPSEEK_URL, FLASH
    import json
    class CustomMeter(Meter):
        @property
        def peak(self):
            return ((self.hit+self.miss)*settings["price_in"]+self.out*settings["price_out"])/1e6

        def reserve(self, body, images=0):
            copy=json.loads(dumps(body))
            for msg in copy.get("messages",[]):
                if isinstance(msg.get("content"),list):
                    for item in msg["content"]:
                        if item.get("type")=="image_url":
                            item["image_url"]["url"]=""
            expected=len(dumps(copy).encode("utf-8"))+512+images*settings["image_tokens"]
            remaining=self.budget-self.peak-expected*settings["price_in"]/1e6
            cap=max(0,math.floor(remaining*1e6/settings["price_out"]))
            if self.unknown or cap<min(256,body["max_tokens"]):raise BudgetStop("Benchmark estimated budget exhausted")
            body["max_tokens"]=min(body["max_tokens"],cap)

        def summary(self):
            result=super().summary()
            # No cache discount or off-peak price is assumed for other vendors.
            result["estimated_cost_cny_offpeak"]=result["estimated_cost_cny_peak"]
            return result

    original=EvidenceAgent.__init__
    def init(self,ctx,layer=None,transport=request,config=None):
        key=os.environ["AVIS_BENCHMARK_API_KEY"]
        # Initialize existing structural state with the supported adapter shape.
        # No remote call occurs in __init__; only this worker uses the custom model.
        original(self,ctx,layer,transport,config=(key,DEEPSEEK_URL,FLASH))
        self.model=settings["model"]
        self.url=settings["url"]
        self.meter=CustomMeter(ctx.budget_cny)
        def compatible_request(body,key,url):
            # JSON schema is already requested in the visual prompt. Do not send
            # provider-specific DeepSeek parameters to another service.
            body=dict(body);body.pop("thinking",None);body.pop("response_format",None)
            return transport(body,key,url)
        self.transport=compatible_request
    EvidenceAgent.__init__=init
