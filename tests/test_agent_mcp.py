import io
import json
import unittest
from unittest.mock import patch

from agent.mcp_server import ToolServer, serve


class MCPTests(unittest.TestCase):
    def server(self): return ToolServer('configs/agent_reduce_sum.json')

    def test_campaign_supports_versioned_repair_feedback(self):
        server = self.server()
        spec = next(t for t in server.handle({"method":"tools/list"})["tools"] if t["name"]=="source_campaign")
        self.assertIn("v2", spec["inputSchema"]["properties"]["repair_feedback"]["enum"])
        options = {"baseline":"report", "operator_skill":True, "repair_feedback":"v2"}
        with patch("agent.source_campaign.start") as start, patch("agent.source_campaign.resume"), patch("agent.source_campaign.summary",return_value={}):
            result = server.handle({"method":"tools/call","params":{"name":"source_campaign","arguments":{
                "operation":"start","id":"repair-mcp",**options}}})
            self.assertFalse(result["isError"])
            start.assert_called_once_with("repair-mcp",**options)

    def test_initialize_list_and_read_only_spec_do_not_launch_work(self):
        server=self.server()
        with patch('agent.mcp_server.launch_search') as launch:
            self.assertEqual(server.handle({'method':'initialize','params':{}})['serverInfo']['name'],'hlk-agent')
            names=[t['name'] for t in server.handle({'method':'tools/list'})['tools']]
            self.assertIn('run_search',names)
            result=server.handle({'method':'tools/call','params':{'name':'describe_task','arguments':{}}})
            self.assertFalse(result['isError']);launch.assert_not_called()

    def test_tool_uses_the_same_bounded_search_and_cannot_run_twice(self):
        server=self.server()
        request={'method':'tools/call','params':{'name':'run_search','arguments':{'policy':'fixed','feedback':'F3'}}}
        with patch('agent.mcp_server.launch_search',return_value=({'status':'completed','outcome':'target_not_met','best_valid':'baseline'},__import__('pathlib').Path('/evidence'))) as launch:
            self.assertFalse(server.handle(request)['isError'])
            self.assertTrue(server.handle(request)['isError'])
            self.assertEqual(launch.call_count,1)

    def test_extra_arguments_cannot_add_commands_or_expand_budgets(self):
        server=self.server()
        with self.assertRaises(ValueError):
            server.handle({'method':'tools/call','params':{'name':'run_search','arguments':{'command':'rm'}}})

    def test_failed_search_is_a_tool_error_instead_of_a_successful_tool_result(self):
        with patch('agent.mcp_server.launch_search',return_value=({'status':'failed','outcome':'target_not_met','best_valid':None},__import__('pathlib').Path('/evidence'))):
            result=self.server().handle({'method':'tools/call','params':{'name':'run_search','arguments':{}}})
            self.assertTrue(result['isError'])

    def test_stdio_is_json_rpc_and_notifications_do_not_emit_responses(self):
        stream=io.StringIO('\n'.join([json.dumps({'jsonrpc':'2.0','id':1,'method':'ping'}),
            json.dumps({'jsonrpc':'2.0','method':'notifications/initialized'}),'{bad'])+'\n')
        output=io.StringIO();serve(self.server(),stream,output)
        rows=[json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['result'],{})
        self.assertEqual(rows[1]['error']['code'],-32700)


if __name__=='__main__': unittest.main()
