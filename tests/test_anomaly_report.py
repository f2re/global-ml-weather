import pytest

from scripts.anomaly_report import tail_gate, wins


@pytest.mark.parametrize("far,pod,expected", [
    (.28, .5, True), (.281, .9, False), (.23, .49, False), (None, .5, None), (.2, None, None)
])
def test_per_lead_gate(far, pod, expected):
    event = dict(interface=dict(far=.30,pod=.5),tail=dict(far=far,pod=pod))
    assert tail_gate(event, 'tail') is expected


def test_ties_not_counted_as_wins():
    item = dict(rmse=dict(noaa=4.,tail=3.))
    data = dict(matched=dict.fromkeys(('u','v','temperature','specific_humidity','geopotential'), item),
                upper=dict.fromkeys(('u','v'),item))
    data['upper']['u'] = dict(rmse=dict(noaa=5.,tail=5.))
    assert wins(data,'tail','noaa') == 6


def test_resample_whole_issues_and_weight_by_pairs():
    from scripts.anomaly_report import sensitivity, VARIABLES
    def issue(n,x):
        item = dict(n=n,rmse=dict(noaa=1.,tail=x))
        return dict(matched=dict.fromkeys(VARIABLES,item),upper=dict.fromkeys(('u','v'),item))
    result = sensitivity([issue(3,2.),issue(7,0.)], 'tail','noaa')
    assert result['upper']['v']['leave_one_out'] == [-1.,1.]
    assert len(result['matched']['temperature']['percentiles']) == 2
