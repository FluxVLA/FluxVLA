# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Hosted CPU test dependencies and test selection contracts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _pinned_requirements(path):
    return {
        line.split('==', 1)[0]: line
        for raw in path.read_text().splitlines()
        if (line := raw.split('#', 1)[0].strip()) and '==' in line
    }


def test_cpu_parquet_tests_install_training_datasets_version():
    runtime = _pinned_requirements(ROOT / 'requirements-base.txt')
    cpu = _pinned_requirements(ROOT / 'test/requirements-cpu.txt')
    assert cpu.get('datasets') == runtime['datasets'], (
        'Hosted Parquet tests need the same datasets pin as training; '
        'a developer environment must not supply an undeclared dependency.')


def test_cpu_manifest_references_existing_test_paths():
    manifest = ROOT / 'test/cpu-tests.txt'
    entries = [
        entry for line in manifest.read_text().splitlines()
        if (entry := line.split('#', 1)[0].strip())
    ]
    assert entries, 'The CPU test manifest must not be empty'
    missing = [
        entry for entry in entries
        if not (ROOT / entry.split('::', 1)[0]).exists()
    ]
    assert not missing, f'Missing CPU test paths: {missing}'


def test_cpu_argument_file_contains_no_empty_pytest_paths():
    # argparse preserves blank argument-file lines as empty paths; pytest then
    # collects the entire repository instead of the intended CPU selection.
    import argparse
    parser = argparse.ArgumentParser(fromfile_prefix_chars='@')
    _, paths = parser.parse_known_args(
        ['@' + str(ROOT / 'test/cpu-tests.txt')])
    assert paths and all(paths)
