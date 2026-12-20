# Designer Agent

Give a squad plain-language orders and connect its actions to your scene in the Inspector.

1. Copy `needle3.cact` into `Assets/StreamingAssets`. In the needle-cs checkout, `tools/fetch.sh` downloads the pinned model to `ref/hf/needle3.cact`.
2. From **Assets > Create > Needle**, create a **Model**, a **Tool Set**, and an **Agent**. Leave the Model's file name at `needle3.cact`. Drag the sample's `SquadTools.json` onto the Tool Set's **Json** field, then assign the Model and Tool Set on the Agent.
3. Add **Needle Agent** to a GameObject and assign the Agent asset. Click **Add Missing Tool and Argument Bindings** to create events for new tools and parameters. If you rename or remove a tool or parameter, review the Inspector warning and edit the old binding by hand to keep its listeners.
4. Expand a tool and wire **Called** to an action, or expand an argument and pick a **Dynamic** listener to pass along its value. For example, `give_item` sends `count` as an integer. **Called With Arguments** exposes the whole JSON object to a listener that takes a string.
5. Add **Order Panel** and assign the Needle Agent component. In Play mode, try “move to 120, 45” or “give Lyra 3 potions”. You can also use **Try an Order** on the component itself. Enable **Capture Results** there to display the last answer.

Set **Persona** on the Agent to give the character facts it always knows. Use **Refuse Below** to set the confidence floor and **Unsure Line** for what to say when the agent withholds an action. Leave **Remember** off for independent orders.

While the agent loads, the component can hold an order. **When Busy** controls what happens when another one arrives. Disabling the component clears the queue and cancels any outstanding work. Tool events run on the main thread in `Update`. Warm submission, polling, and dynamic integer, number, and boolean events allocate no managed memory on the main thread. Text and JSON listeners, captured results, Console logging, and the sample panel can allocate.
