#!/usr/bin/env python3

import yaml
import sys
import os
from typing import Dict, List, Any


class TestRunner:
    def __init__(self, test_file: str):
        self.test_file = test_file
        self.results = {
            'passed': 0,
            'failed': 0,
            'total': 0
        }
        self.failures = []

    def load_tests(self) -> Dict[str, Any]:
        with open(self.test_file, 'r') as f:
            return yaml.safe_load(f)

    def evaluate_expression(self, expression: str) -> Any:
        try:
            return eval(expression)
        except Exception as e:
            raise ValueError(f"Error evaluating expression '{expression}': {e}")

    def run_assertion(self, assertion: Dict[str, Any], test_name: str) -> bool:
        expression = assertion.get('expression', '')
        expected = assertion.get('expected')
        
        try:
            result = self.evaluate_expression(expression)
            
            if result == expected:
                return True
            else:
                self.failures.append({
                    'test': test_name,
                    'expression': expression,
                    'expected': expected,
                    'got': result
                })
                return False
        except Exception as e:
            self.failures.append({
                'test': test_name,
                'expression': expression,
                'error': str(e)
            })
            return False

    def run_test(self, test: Dict[str, Any]) -> None:
        test_name = test.get('name', 'Unnamed test')
        test_type = test.get('type', 'assert')
        
        if test_type == 'assert':
            assertions = test.get('assertions', [])
            for assertion in assertions:
                self.results['total'] += 1
                if self.run_assertion(assertion, test_name):
                    self.results['passed'] += 1
                else:
                    self.results['failed'] += 1

    def run(self) -> int:
        print(f"Loading tests from: {self.test_file}")
        print("-" * 60)
        
        try:
            test_suite = self.load_tests()
            suite_name = test_suite.get('name', 'Test Suite')
            description = test_suite.get('description', '')
            
            print(f"Test Suite: {suite_name}")
            if description:
                print(f"Description: {description}")
            print("-" * 60)
            
            tests = test_suite.get('tests', [])
            
            for test in tests:
                test_name = test.get('name', 'Unnamed test')
                print(f"\nRunning: {test_name}")
                self.run_test(test)
            
            print("\n" + "=" * 60)
            print("Test Results:")
            print(f"  Total:  {self.results['total']}")
            print(f"  Passed: {self.results['passed']}")
            print(f"  Failed: {self.results['failed']}")
            print("=" * 60)
            
            if self.failures:
                print("\nFailures:")
                for failure in self.failures:
                    print(f"\n  Test: {failure['test']}")
                    print(f"    Expression: {failure['expression']}")
                    if 'error' in failure:
                        print(f"    Error: {failure['error']}")
                    else:
                        print(f"    Expected: {failure['expected']}")
                        print(f"    Got: {failure.get('got', 'N/A')}")
            
            return 1 if self.results['failed'] > 0 else 0
            
        except FileNotFoundError:
            print(f"Error: Test file not found: {self.test_file}")
            return 1
        except yaml.YAMLError as e:
            print(f"Error parsing YAML: {e}")
            return 1
        except Exception as e:
            print(f"Error running tests: {e}")
            return 1


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_runner.py <test_file.yml>")
        sys.exit(1)
    
    test_file = sys.argv[1]
    
    if not os.path.exists(test_file):
        print(f"Error: Test file not found: {test_file}")
        sys.exit(1)
    
    runner = TestRunner(test_file)
    exit_code = runner.run()
    sys.exit(exit_code)


if __name__ == '__main__':
    main()

