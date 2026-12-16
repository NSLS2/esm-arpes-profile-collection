import os
import time
import redis

import nslsii
from nslsii.sync_experiment import sync_experiment as sync_exp
from ophyd.signal import EpicsSignalBase

from IPython import get_ipython
from IPython.terminal.prompts import Prompts, Token
from tiled.client import from_profile, from_uri
from databroker import Broker

from bluesky_tiled_plugins import BufferingWrapper, TiledInserter


os.environ["MPLBACKEND"] = "Qt5Agg"

def sync_experiment(proposals):
    sync_exp(proposal_ids=proposals)
    if not (tiled_reading_api_key := apikey_redis_client.get("esm-arpes-apikey-active")):
        raise ValueError(
            "Failed to retrieve Tiled API key from Redis!\n"
            "Please try again to generate a new API key."
        )
    tiled_reading_client.context.api_key=tiled_reading_api_key


apikey_redis_client = redis.Redis(
    host=f"info.esm.nsls2.bnl.gov",
    port=6379,
    db=15,
    decode_responses=True,
)


if not (tiled_reading_api_key := apikey_redis_client.get("esm-arpes-apikey-active")):
    proposals = input(
        "Please enter the proposal(s) you would like to activate, separated by commas.\n"
        "Enter proposal(s): "
    )
    proposals = proposals.strip().split(",")
    try:
        sync_exp(proposal_ids=[int(proposal.strip()) for proposal in proposals])
        tiled_reading_api_key = apikey_redis_client.get("esm-arpes-apikey-active")
    except Exception:
        print("Failed to activate requested proposals, please try again.")
        raise

# Initialize (user-authenticated) Tiled reading client
tiled_reading_client = from_uri("http://tiled.nsls2.bnl.gov", api_key=tiled_reading_api_key, remember_me=False)["arpes"]["migration"]
tiled_reading_client.context.http_client.headers['tiled-qos'] = 'acquisition'

# Set timeout for all EpicsSignalBase objects
EpicsSignalBase.set_defaults(timeout=10.0, connection_timeout=10.0)

# Configure a Tiled writing client
TILED_BACKUP_ROOT = "/nsls2/data/esm/arpes/shared/config/bluesky/tiled_backup"
tiled_writing_client = from_profile("nsls2", api_key=os.environ["TILED_BLUESKY_WRITING_API_KEY_ARPES"])["arpes"]
tiled_writing_client_raw = tiled_writing_client["raw"]
tiled_writing_client_raw.context.http_client.headers['tiled-qos'] = 'acquisition'

tiled_inserter = TiledInserter(
    tiled_writing_client_raw,
    "arpes",
    backup_directory=f"{TILED_BACKUP_ROOT}/raw",
)
tiled_inserter = BufferingWrapper(tiled_inserter)  # in-process queue: RE never blocks

# Configure RE + other services
nslsii.configure_base(get_ipython().user_ns,
                      tiled_inserter,
                      publish_documents_with_kafka="arpes",
                      redis_prefix="esm-arpes-",
                      redis_url="info.esm.nsls2.bnl.gov",
                      configure_logging=False, # disable legacy logging
                      )


# Set ipython startup dir variable (used in some modules):
PROFILE_STARTUP_PATH = os.path.abspath(get_ipython().profile_dir.startup_dir)

def proposal_path_template():
    """Return a template string for the proposal path with {cycle} and {data_session} placeholders."""
    return "/nsls2/data/esm/proposals/{cycle}/{data_session}"

def proposal_path(cycle, data_session):
    return proposal_path_template().format(cycle=cycle, data_session=data_session)


db = Broker(tiled_reading_client)  # Keep for backcompatibility with older code that uses databroker

# Set up custom prompt to show proposal ID
class ProposalIDPrompt(Prompts):
    def in_prompt_tokens(self, cli=None):
        return [
            (
                Token.Prompt,
                f"{RE.md.get('data_session', 'N/A')} [",
            ),
            (Token.PromptNum, str(self.shell.execution_count)),
            (Token.Prompt, "]: "),
        ]

ip = get_ipython()
ip.prompts = ProposalIDPrompt(ip)
nslsii.configure_bluesky_json_logging(ipython=ip, RE=RE)