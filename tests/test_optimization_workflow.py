"""Tests for the programmatic constraints of the closed-loop optimization workflow.

The evaluation steps of Algorithm 1 are implemented as tools, i.e. deterministic
Python executed outside the language model, and are therefore the parts of the loop
that can be verified directly. These tests cover rejection of invalid molecules,
agreement of the reported scores with RDKit, determinism across repeated rounds, and
the behaviour of the agent loop when a proposed molecule fails the validity check.
"""

import warnings

import pytest
from langchain.agents.agent_types import AgentType
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors

import dziner.sascorer
from dziner import dZiner, prompts
from dziner.tools import drug_chemical_feasibility, mol_chemical_feasibility
from fake_llm import FakeChatModel

warnings.filterwarnings("ignore", category=DeprecationWarning)
RDLogger.DisableLog("rdApp.*")

VALID = "CN1CCN(C2=C(NC(C3=CC=CC=C3Cl)=O)C=C([N+]([O-])=O)C=C2)CC1"  # WDR5-0102
INVALID = [
    "C1CCCCC",          # unclosed ring
    "c1ccccc",          # unclosed aromatic ring
    "C(C)(C)(C)(C)C",   # five-valent carbon
    "notasmiles",       # not a SMILES at all
]


@pytest.mark.parametrize("tool", [mol_chemical_feasibility, drug_chemical_feasibility])
@pytest.mark.parametrize("smiles", INVALID)
def test_invalid_molecules_are_rejected(tool, smiles):
    """An unparseable SMILES is reported as invalid and never raises."""
    result = tool.func(smiles)
    assert result[0] == "Invalid SMILES"
    assert all(score == 0 for score in result[1:-1])


@pytest.mark.parametrize("tool", [mol_chemical_feasibility, drug_chemical_feasibility])
def test_valid_molecule_is_accepted(tool, smiles=VALID):
    assert tool.func(smiles)[0] == "Valid SMILES"


def test_reported_scores_match_rdkit():
    """The scores returned to the agent are the RDKit values, not model output."""
    _, sa, mw, qed, returned = drug_chemical_feasibility.func(VALID)
    mol = Chem.MolFromSmiles(VALID)
    assert returned == VALID
    assert sa == pytest.approx(dziner.sascorer.calculateScore(mol))
    assert mw == pytest.approx(Descriptors.MolWt(mol))
    assert qed == pytest.approx(QED.qed(mol))


def test_feasibility_is_deterministic_across_rounds():
    """Repeated evaluation of the same molecule gives identical results."""
    repeats = [drug_chemical_feasibility.func(VALID) for _ in range(5)]
    assert all(r == repeats[0] for r in repeats)


def test_newlines_in_smiles_are_handled():
    """Agents occasionally emit SMILES with line breaks, which must still parse."""
    assert drug_chemical_feasibility.func(f"\n{VALID}\n")[0] == "Valid SMILES"


def _build_agent(responses, tools, max_iterations=2, n_design_iterations=1):
    return dZiner(
        tools=tools,
        property="Binding affinity",
        model=FakeChatModel(responses=responses),
        max_iterations=max_iterations,
        n_design_iterations=n_design_iterations,
        suffix=prompts.SUFFIX.format(
            property="Binding affinity", n_design_iterations=n_design_iterations,
            input="{input}", agent_scratchpad="{agent_scratchpad}",
            tool_desc="{tool_desc}"),
        format_instructions=prompts.FORMAT_INSTRUCTIONS.format(
            tool_names=", ".join(t.name for t in tools)),
        agent_type=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
    )


def test_step_cap_terminates_a_loop_that_never_concludes():
    """The cap on agent steps is programmatic and bounds a non-terminating loop."""
    tools = [drug_chemical_feasibility]
    never_finishes = [
        f"Thought: Checking a molecule.\n"
        f"Action: drug_chemical_feasibility\nAction Input: {VALID}"
    ]
    agent = _build_agent(never_finishes, tools, max_iterations=3).agent
    result = agent.invoke({
        "input": f"Make changes to {VALID} to improve binding affinity.",
        "tool_desc": [t.description for t in tools],
    })
    assert result is not None
    assert len(result.get("intermediate_steps", [])) <= 3


def test_configured_design_budget_reaches_the_agent_prompt():
    """The requested number of candidates is injected into the instructions."""
    agent = _build_agent(["Final Answer: done"], [drug_chemical_feasibility],
                         n_design_iterations=7)
    assert "7 new SMILES candidates" in agent.suffix
    assert "Binding affinity" in agent.prefix


def test_agent_completes_when_a_proposal_is_invalid():
    """An invalid proposal is flagged by the tool and does not abort the run."""
    responses = [
        "Thought: I will propose a modification.\n"
        "Action: drug_chemical_feasibility\nAction Input: C1CCCCC",
        'Thought: That molecule was invalid, so I keep the starting molecule.\n'
        'Final Answer: {"Iteration": 1, "SMILES": "%s", "Validity": "Invalid"}' % VALID,
    ]
    tools = [drug_chemical_feasibility]
    agent = dZiner(
        tools=tools,
        property="Binding affinity",
        model=FakeChatModel(responses=responses),
        max_iterations=2,
        n_design_iterations=1,
        suffix=prompts.SUFFIX.format(
            property="Binding affinity", n_design_iterations=1,
            input="{input}", agent_scratchpad="{agent_scratchpad}",
            tool_desc="{tool_desc}"),
        format_instructions=prompts.FORMAT_INSTRUCTIONS.format(
            tool_names=", ".join(t.name for t in tools)),
        agent_type=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
    ).agent

    result = agent.invoke({
        "input": f"Make changes to {VALID} to improve binding affinity.",
        "tool_desc": [t.description for t in tools],
    })
    assert result is not None
    assert "Invalid SMILES" in str(result.get("intermediate_steps", ""))
