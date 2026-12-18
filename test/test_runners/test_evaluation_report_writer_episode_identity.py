import json
from pathlib import Path

from fluxvla.engines.runners.serving import evaluation_report_writer


def _started_report_writer(tmp_path, benchmark='robodojo'):
    report_writer = evaluation_report_writer.FluxVLAEvaluationReportWriter(
        result_root=tmp_path,
        config_path=tmp_path / 'config.py',
        ckpt_path=tmp_path / 'model.pt',
        eval_config={
            'model_family': 'pi05',
            'num_trials_per_task': 1,
            'task_suite_name': benchmark,
        },
        report_kind=benchmark,
        logger=lambda message: None,
    )
    task = {
        'task_id': 'pick',
        'task_index': 0,
        'description': 'Pick',
        'metadata': {
            'benchmark': benchmark,
        },
    }
    run_start = dict(
        schema_version='1.0',
        run_name='test-run',
        base_seed=7,
        episodes_per_task=1,
        max_episode_steps=10,
        execute_horizon=None,
        total_tasks=1,
        total_episodes=1,
        tasks=[task],
    )
    response = report_writer.process_event(
        'run_start',
        request_id='request-1',
        run_session_id='session',
        sequence=1,
        payload=run_start,
    )
    assert response['accepted'] is True
    return report_writer


def _episode_start_payload(environment_case_index=None):
    return {
        'task_id': 'pick',
        'episode_index': 0,
        'policy_seed': 7,
        'environment_seed': None,
        'environment_case_index': environment_case_index,
        'episode_id': 'session:1',
        'started_at': '2026-10-10T00:00:00+00:00',
    }


def test_report_writer_accepts_retried_episode_identity(tmp_path):
    report_writer = _started_report_writer(tmp_path)

    response = report_writer.process_event(
        'episode_start',
        request_id='request-2',
        run_session_id='session',
        sequence=2,
        payload=_episode_start_payload(0),
    )
    assert response['accepted'] is True

    retry = _episode_start_payload(1)
    response = report_writer.process_event(
        'episode_start',
        request_id='request-3',
        run_session_id='session',
        sequence=3,
        payload=retry,
    )
    assert response['accepted'] is True

    response = report_writer.process_event(
        'episode_end',
        request_id='request-4',
        run_session_id='session',
        sequence=4,
        payload={
            **retry,
            'success': False,
            'episode_return': 0.0,
            'steps': 10,
            'duration_s': 1.0,
            'termination_reason': 'terminated',
            'model_calls': 1,
            'completed_episodes': 1,
            'total_episodes': 1,
        },
    )

    assert response['accepted'] is True


def test_robolab_report_counts_only_native_results(tmp_path):
    for native_frozen in (False, True):
        report = _started_report_writer(
            tmp_path / str(native_frozen), benchmark='robolab')

        def send(sequence, event, payload):
            return report.process_event(
                event,
                request_id=f'request-{sequence}',
                run_session_id='session',
                sequence=sequence,
                payload=payload)

        episode = _episode_start_payload(0)
        assert send(2, 'episode_start', episode)['accepted']
        result = dict(
            episode,
            success=native_frozen,
            episode_return=0.0,
            steps=10,
            duration_s=1.0,
            termination_reason='terminated',
            model_calls=1,
            completed_episodes=1,
            total_episodes=1,
            info=dict(
                native_frozen=native_frozen,
                native_result=({
                    'success': True,
                    'step': 10
                } if native_frozen else {})))
        if native_frozen:
            assert not send(3, 'episode_end', dict(result,
                                                   success=False))['accepted']
        response = report.process_event(
            'episode_end',
            request_id='valid-result',
            run_session_id='session',
            sequence=3,
            payload=result)
        assert response['accepted'], response
        response = send(
            4, 'run_end',
            dict(
                status='finished',
                completed_episodes=1,
                total_episodes=1,
                finished_at='2026-10-10T00:00:01+00:00',
                duration_s=1.0))
        assert response['accepted'], response
        summary = json.loads(Path(response['summary_path']).read_text())
        assert summary['suite_stats']['robolab']['total_trials'] == int(
            native_frozen)
        assert summary['suite_stats']['robolab']['total_successes'] == int(
            native_frozen)
        assert summary['overall']['unscored_episodes'] == int(
            not native_frozen)
