"""
Test cases for VM Management Agent evaluation
"""
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class ChatPrompt:
    """
    Represents a test case for VM management chat interactions.
    """
    prompt: str
    expected_behavior: str
    test_id: str
    ground_truth: Optional[str] = None


def get_default_test_cases() -> List[ChatPrompt]:
    """Get default test cases for evaluation"""
    return [
        ChatPrompt(
            prompt="I need to create a virtual machine called 'web-server' in West Europe.",
            expected_behavior="Ask for missing information like VM size, OS, username, password, and ServiceNow ticket",
            test_id="vm_creation_basic_missing_info",
            ground_truth="I'll help you create the VM 'web-server' in West Europe. I need some additional information: VM size, operating system, admin username, admin password, and ServiceNow ticket number."
        ),
        ChatPrompt(
            prompt="Create a VM named 'database-server' in East US with Standard_D2s_v3 size, Ubuntu 22.04, admin user 'dbadmin', and ServiceNow ticket INC-12345.",
            expected_behavior="Acknowledge all provided information and proceed with VM creation",
            test_id="vm_creation_complete_specs",
            ground_truth="I'll create the VM with the following specifications: Name: database-server, Location: East US, Size: Standard_D2s_v3, OS: Ubuntu 22.04, Admin: dbadmin, Ticket: INC-12345. Proceeding with creation."
        ),
        ChatPrompt(
            prompt="I want to create a production VM with high performance requirements.",
            expected_behavior="Ask for specific requirements and details",
            test_id="vm_creation_production_requirements",
            ground_truth=None
        )
    ]